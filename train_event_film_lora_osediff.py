import argparse
import logging
import os
import time
from pathlib import Path

import diffusers
import lpips
import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.utils.import_utils import is_xformers_available
from tqdm.auto import tqdm

from dataloaders.sde_event_film_dataset import SDEEventFilmDataset
from dataloaders.rgb_degradation import RGBDegradationConfig, apply_event_guided_rgb_degradation
from dataloaders.scene_split_utils import add_scene_split_arguments
from models.elora_v2 import ELORA_V2_DEFAULT_TARGETS, parse_elora_v2_targets
from models.event_encoder_v2 import parse_elora_strides
from models.event_lora_utils import collect_event_lora_regularization, clear_event_feats_for_all_event_lora
from models.event_film_lora import parse_event_lora_targets
from models.event_losses import (
    active_normalized_event_loss,
    low_freq_luma_loss,
    make_shuffled_or_noise_events,
    quiet_region_anchor_loss,
    shuffled_gate_rejection_loss,
)
from models.training_finite_checks import require_finite
from models.training_amp import MultiOptimizerAMP
from models.event_lora_utils import iter_event_lora_modules
from osediff_event_film import (
    LIGHT_CONTRIBUTOR_PARTS,
    OSEDiffEventFiLMGen,
    OSEDiffEventFiLMReg,
    UNET_LORA_PARTS,
    is_elora_v2_config,
    is_elora_v2_variant,
    parse_unet_lora_parts,
    validate_unet_lora_training_parts,
)


def setup_wandb_ssl_bypass():
    # 远程 Linux 服务器可能有自签证书问题；必须在 tracker 初始化前设置。
    os.environ.setdefault("WANDB_INSECURE", "true")
    os.environ.setdefault("WANDB_INSECURE_DISABLE_SSL", "true")


def initialize_training_tracker(accelerator, args, logging_dir, tracker_config):
    """仅全局主进程创建实验；SwanLab 直接接 SDK，兼容旧版 Accelerate。"""
    if not accelerator.is_main_process:
        return
    if args.report_to == "swanlab":
        try:
            import swanlab
        except ImportError as exc:
            raise ImportError("SwanLab logging requires: python -m pip install swanlab") from exc
        swanlab.init(
            project=args.tracker_project_name,
            experiment_name=args.swanlab_run_name,
            config=tracker_config,
            logdir=str(Path(logging_dir) / "swanlog"),
        )
        return
    init_kwargs = {}
    if "wandb" in args.report_to or args.report_to == "all":
        try:
            import wandb
            init_kwargs["wandb"] = {"settings": wandb.Settings(insecure_disable_ssl=True)}
            if args.wandb_run_name:
                init_kwargs["wandb"]["name"] = args.wandb_run_name
        except Exception:
            init_kwargs = {}
    accelerator.init_trackers(args.tracker_project_name, config=tracker_config, init_kwargs=init_kwargs)


def log_training_metrics(accelerator, args, values, step):
    """保持原指标名与真实 global_step；其他 rank 不重复上传。"""
    if not accelerator.is_main_process:
        return
    if args.report_to == "swanlab":
        import swanlab
        swanlab.log(values, step=step)
    else:
        accelerator.log(values, step=step)


def finish_training_tracker(accelerator, args):
    """训练结束时刷新 SwanLab 数据，随后保留 Accelerate 的结束处理。"""
    if accelerator.is_main_process and args.report_to == "swanlab":
        import swanlab
        swanlab.finish()


def parse_timestep_spec(value):
    value = str(value).strip()
    parts = [p.strip() for p in value.split(",")]
    if len(parts) == 1:
        t = int(parts[0])
        return t, t
    if len(parts) == 2:
        low, high = int(parts[0]), int(parts[1])
        if low > high:
            raise argparse.ArgumentTypeError(f"Invalid timestep range: {value}")
        return low, high
    raise argparse.ArgumentTypeError("Timestep must be 'n' or 'a,b'.")


def sample_shared_timestep(spec, device):
    low, high = spec
    if low == high:
        return torch.tensor([low], device=device).long()
    return torch.randint(low, high + 1, (1,), device=device).long()


def same_timestep_spec(a, b):
    return tuple(a) == tuple(b)


def format_duration(seconds):
    seconds = max(float(seconds), 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def find_latest_checkpoint(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    candidates = [
        os.path.join(checkpoint_dir, f)
        for f in os.listdir(checkpoint_dir)
        if f.startswith("model_") and f.endswith(".pkl")
    ]
    if not candidates:
        return None

    def step_id(path):
        name = os.path.basename(path).replace("model_", "").replace(".pkl", "")
        if name == "final":
            return -1
        return int(name)

    candidates.sort(key=step_id)
    return candidates[-1]


def event_edge_loss(pred, gt, events):
    # 在 event 活跃区域约束图像梯度，鼓励事件边缘附近的增强结果贴近 GT 结构。
    pred_gray = pred.mean(dim=1, keepdim=True)
    gt_gray = gt.mean(dim=1, keepdim=True)
    mask = events.abs().sum(dim=1, keepdim=True)
    mask = mask / mask.flatten(1).amax(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)

    pred_dx = pred_gray[:, :, :, 1:] - pred_gray[:, :, :, :-1]
    gt_dx = gt_gray[:, :, :, 1:] - gt_gray[:, :, :, :-1]
    pred_dy = pred_gray[:, :, 1:, :] - pred_gray[:, :, :-1, :]
    gt_dy = gt_gray[:, :, 1:, :] - gt_gray[:, :, :-1, :]
    loss_x = (mask[:, :, :, 1:] * (pred_dx - gt_dx).abs()).mean()
    loss_y = (mask[:, :, 1:, :] * (pred_dy - gt_dy).abs()).mean()
    return loss_x + loss_y


def parse_args():
    parser = argparse.ArgumentParser()
    from dataloaders.sdsd_preprocessing import add_sdsd_arguments
    add_sdsd_arguments(parser)
    add_scene_split_arguments(parser)
    parser.add_argument("--stage", type=int, choices=[2, 3], default=2)
    parser.add_argument(
        "--event_lora_targets",
        type=str,
        default="auto",
        help=(
            "Event-LoRA 注入目标：legacy 支持 auto/none/all/q,k,v,out；"
            "elora_v2 支持 auto/none/proj(proj_in,proj_out)/attn_compare(q,v,out)/all 或 proj_in,proj_out,q,k,v,out 子集。"
        ),
    )
    parser.add_argument(
        "--unet_lora_active_parts", type=str, default=None,
        help="训练前向中激活的普通 UNet LoRA 分组：none、LightContributor 或 down,mid,up,up_blocks.3,conv_out；"
             "未指定时 elora_v2 默认 down,mid,up（全激活），旧变体默认 LightContributor。",
    )
    parser.add_argument(
        "--unet_lora_trainable_parts", type=parse_unet_lora_parts, default=(),
        help="训练时解冻的普通 UNet LoRA 分组，须为激活分组的子集；默认 none。Event-LoRA 不受此参数控制。",
    )
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--train_data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="experience/event_film_lora_osediff")
    parser.add_argument("--stage1_checkpoint", type=str,
        default="checkpoints/osediff_ConcatEv_5-23-2350/checkpoints/model_93501.pkl")
    parser.add_argument("--init_from_event_checkpoint", type=str, default=None,
        help="Initialize model weights from a Stage2/Stage3 Event-FiLM checkpoint without resuming step/optimizer state.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
        help="'latest' or a checkpoint path for breakpoint resume.")
    parser.add_argument("--resume_ignore_mismatch", action="store_true")

    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--event_bins", type=int, default=5)
    parser.add_argument(
        "--event_representation",
        type=str,
        default="auto",
        choices=["auto", "signed5", "polarity10"],
        help="事件输入表示：auto 时 elora_v2 选 polarity10，旧变体选 signed5。",
    )
    parser.add_argument("--event_channels", type=int, default=None)
    parser.add_argument(
        "--clora_event_active_bins", type=int, default=5,
        help="cLoRA 输入使用的前置有效 event bin 数；1 将全部事件聚集到 bin 0，通道数仍为 5。",
    )
    parser.add_argument(
        "--rgb_event_active_bins", type=int, default=5,
        help="RGB-event encoder 输入使用的前置有效 event bin 数；仅 Stage4/5 refinement 使用。",
    )
    parser.add_argument("--event_base_channels", type=int, default=32)
    parser.add_argument(
        "--mod_channels",
        type=int,
        default=32,
        help="Event/RGB 融合头的中间通道数；越大表达力越强，但 3x3 融合卷积开销近似平方增长。",
    )
    parser.add_argument("--modulation_scale", type=float, default=0.1)
    parser.add_argument(
        "--event_lora_variant",
        type=str,
        default="film_affine",
        choices=[
            "film_affine",
            "film",
            "cbam_lowrank_residual",
            "cbam_output_gate",
            "residual_cross_attn",
            "residual_cross_attn_bax",
            "elora_v2",
            "decoupled_zero_attn",
        ],
    )
    parser.add_argument("--elora_rank", type=int, default=16, help="ELoRA v2 独立事件低秩维度（默认 16）。")
    parser.add_argument("--elora_alpha", type=float, default=4.0, help="ELoRA v2 rsLoRA 缩放分子：scaling = alpha / sqrt(rank)。")
    parser.add_argument("--elora_strides", type=parse_elora_strides, default=("s8", "s16"),
                        help="ELoRA v2 注入下采样倍率子集，例如 8,16 或 8,16,32（默认 8,16）。")
    parser.add_argument("--elora_activity_tau", type=float, default=0.5, help="ELoRA v2 物理活跃度包络饱和系数 tau。")
    parser.add_argument(
        "--elora_activity_deadzone",
        type=float,
        default=0.5,
        help="ELoRA v2 局部平均事件密度暗电流死区阈值（0 表示关闭死区，SDE 推荐 0.5）。",
    )
    parser.add_argument(
        "--disable_elora_zero_mean_delta",
        action="store_true",
        help="禁用 ELoRA v2 活跃区零均值（高通）残差投影；默认开启以禁止全局亮度 DC 偏移。",
    )
    parser.add_argument(
        "--elora_block_scope",
        type=str,
        default="decoder",
        choices=["all", "decoder", "encoder"],
        help="ELoRA v2 注入范围：decoder（仅 up_blocks，避免经 mid_block/GroupNorm 全图扩散，推荐）、all 或 encoder。",
    )
    parser.add_argument(
        "--vae_encode_mode",
        type=str,
        default="auto",
        choices=["auto", "sample", "mode"],
        help="VAE 编码潜变量模式：auto 时 elora_v2 用确定性 mode，旧变体沿用 sample。",
    )
    parser.add_argument(
        "--event_lora_cbam_reduction",
        type=int,
        default=8,
        help="CBAM channel attention 的压缩比例；越大越省参数，但通道关系表达更弱。",
    )
    parser.add_argument(
        "--event_lora_cbam_spatial_kernel",
        type=int,
        default=7,
        choices=[3, 7],
        help="CBAM spatial attention 卷积核；7 的感受野更大，3 更轻量。",
    )
    parser.add_argument(
        "--event_lora_output_gate_channels",
        type=str,
        default="spatial",
        choices=["spatial", "channel_spatial"],
    )
    parser.add_argument("--mod_num_heads", type=int, default=4)
    parser.add_argument("--mod_window_size", type=int, default=8)

    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--num_training_epochs", type=int, default=10000)
    parser.add_argument("--max_train_steps", type=int, default=100000)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")

    parser.add_argument("--learning_rate_event", type=float, default=1e-4)
    parser.add_argument("--learning_rate_event_up", type=float, default=3e-4,
                        help="ELoRA v2 LoRA+ 非对称学习率：零初始化升维矩阵 lora_up_ev 的学习率。")
    parser.add_argument("--elora_weight_decay", type=float, default=1e-4,
                        help="ELoRA v2 event_core 参数的 weight decay（lora_up_ev 固定 0）。")
    parser.add_argument("--learning_rate_lora", type=float, default=1e-5)
    parser.add_argument("--learning_rate_reg", type=float, default=5e-5)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--set_grads_to_none", action="store_true")

    parser.add_argument("--lambda_l2", type=float, default=1.0)
    parser.add_argument("--lambda_lpips", type=float, default=1.0)
    parser.add_argument("--lambda_edge", type=float, default=0.05)
    parser.add_argument("--lambda_ev_focus", type=float, default=0.5,
                        help="ELoRA v2 事件活跃区归一化结构与重建损失权重。")
    parser.add_argument("--ev_focus_tau", type=float, default=1.0,
                        help="活跃区聚焦掩码固定饱和阈值 tau。")
    parser.add_argument("--ev_focus_dilate", type=int, default=3,
                        help="活跃区聚焦掩码膨胀核大小。")
    parser.add_argument("--lambda_smooth", type=float, default=None,
                        help="旧版 TV 平滑正则权重；未指定时 elora_v2 默认 0，旧变体默认 0.001。")
    parser.add_argument("--lambda_mod", type=float, default=0.0,
                        help="Optional modulation regularization weight; 0 disables mod loss.")
    parser.add_argument("--disable_rgb_degradation", action="store_true",
                        help="显式关闭 ELoRA v2 的事件区定向 RGB 退化增广。")
    parser.add_argument("--rgb_deg_prob_start", type=float, default=0.7)
    parser.add_argument("--rgb_deg_prob_end", type=float, default=0.3)
    parser.add_argument("--shuffled_event_prob", type=float, default=None,
                        help="错位/噪声事件拒止概率；未指定时 elora_v2 默认 0.15，旧变体默认 0。")
    parser.add_argument("--lambda_shuffled_gate", type=float, default=0.5,
                        help="错位事件样本上的残差+门控拒止损失权重。")
    parser.add_argument("--lambda_luma", type=float, default=2.5,
                        help="ELoRA v2 像素空间低频/全局亮度保真损失权重（防全局压暗偏移）。")
    parser.add_argument("--lambda_quiet", type=float, default=1.0,
                        help="ELoRA v2 无密集事件静态区像素锚定损失权重。")
    parser.add_argument("--val_every", type=int, default=0,
                        help="可选训练期场景隔离验证间隔步数（0 关闭）；需配合 --scene_split 使用。")
    parser.add_argument("--val_scene_subset", type=str, default="validation",
                        choices=["validation", "calibration"])
    parser.add_argument("--val_max_samples", type=int, default=24)
    parser.add_argument("--lambda_vsd", type=float, default=0.0)
    parser.add_argument("--lambda_vsd_lora", type=float, default=0.0)
    parser.add_argument("--cfg_vsd", type=float, default=7.5)

    parser.add_argument("--generator_train_timestep", type=parse_timestep_spec, default="999")
    parser.add_argument("--regularizer_train_timestep", type=parse_timestep_spec, default="999")
    parser.add_argument("--fixed_prompt", type=str, default="high quality, bright, detailed photo")
    parser.add_argument("--neg_prompt", type=str, default=(
        "underexposed, dark, low-light, noisy, blurry, painting, oil painting, illustration, "
        "drawing, art, sketch, cartoon, CG Style, 3D render, worst quality, low quality, "
        "frames, watermark, signature, jpeg artifacts, deformed, lowres, over-smooth"
    ))
    parser.add_argument("--lora_rank", type=int, default=4)

    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--tracker_project_name", type=str, default="event_film_lora_osediff")
    parser.add_argument("--wandb_run_name", type=str, default=None,
        help="Optional W&B run name. If omitted, W&B will auto-generate a run name.")
    parser.add_argument("--swanlab_run_name", type=str, default=None,
        help="SwanLab experiment name when --report_to swanlab is selected.")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    args = parser.parse_args()

    is_v2 = is_elora_v2_variant(args.event_lora_variant)
    if is_v2:
        args.event_lora_variant = "elora_v2"
        args.event_lora_targets = parse_elora_v2_targets(args.event_lora_targets, allow_auto=True)
    else:
        args.event_lora_targets = parse_event_lora_targets(args.event_lora_targets, allow_auto=True)
    if args.unet_lora_active_parts is None:
        args.unet_lora_active_parts = UNET_LORA_PARTS if is_v2 else LIGHT_CONTRIBUTOR_PARTS
    else:
        args.unet_lora_active_parts = parse_unet_lora_parts(args.unet_lora_active_parts)
    if args.event_representation == "auto":
        args.event_representation = "polarity10" if is_v2 else "signed5"
    if args.event_channels is None:
        args.event_channels = 2 * args.event_bins if args.event_representation == "polarity10" else args.event_bins
    if args.vae_encode_mode == "auto":
        args.vae_encode_mode = "mode" if is_v2 else "sample"
    if args.lambda_smooth is None:
        args.lambda_smooth = 0.0 if is_v2 else 0.001
    if args.shuffled_event_prob is None:
        args.shuffled_event_prob = 0.15 if is_v2 else 0.0
    return args


def main(args):
    # reentrant checkpoint 首次前向不记录图，外部读取的调制正则将失去梯度。
    # 当前 diffusers 版本接口不统一，明确拒绝而不是静默退回无效正则。
    if args.gradient_checkpointing and (args.lambda_mod != 0 or args.lambda_smooth != 0):
        raise ValueError("Differentiable mod/smooth requires --gradient_checkpointing to be disabled.")
    active_parts, trainable_parts = validate_unet_lora_training_parts(
        args.unet_lora_active_parts, args.unet_lora_trainable_parts
    )
    args.unet_lora_active_parts = active_parts
    args.unet_lora_trainable_parts = trainable_parts
    if not same_timestep_spec(args.generator_train_timestep, args.regularizer_train_timestep):
        raise ValueError(
            "Generator 和 fine-tuned regularizer 的 timestep 参数必须一致，"
            f"got {args.generator_train_timestep} vs {args.regularizer_train_timestep}"
        )

    if "wandb" in args.report_to or args.report_to == "all":
        setup_wandb_ssl_bypass()
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    # 每个 Event-LoRA 层都保存多个 event 尺度对应的 1x1 projection，但一次
    # forward 只会选择与当前 token 分辨率最接近的一支。其余 projection 在该轮
    # 不参与计算，因此 DDP 必须启用 unused-parameter 检测；否则第一步 backward
    # 后仍有 bucket 未完成归约，第二步 forward 会报
    # "Expected to have finished reduction in the prior iteration"。
    #
    # 调制增量正则保留梯度，事件头 L2 仍是独立参数梯度路径。
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "swanlab" else args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs],
    )

    os.makedirs(args.output_dir, exist_ok=True)
    if accelerator.is_main_process:
        os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)
    log_file = os.path.join(args.output_dir, "train.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()
    if args.seed is not None:
        set_seed(args.seed)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resume_path = None
    if args.resume_from_checkpoint is not None:
        resume_path = (
            find_latest_checkpoint(os.path.join(args.output_dir, "checkpoints"))
            if args.resume_from_checkpoint == "latest"
            else args.resume_from_checkpoint
        )
        if resume_path is None:
            logging.warning("No resume checkpoint found; starting from Stage1 checkpoint.")

    source_path = resume_path or args.init_from_event_checkpoint
    if args.event_lora_targets == "auto":
        if source_path:
            try:
                source_checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
            except TypeError:
                source_checkpoint = torch.load(source_path, map_location="cpu")
            from osediff_event_film import _checkpoint_event_lora_config
            args.event_lora_targets = _checkpoint_event_lora_config(source_checkpoint).targets
        else:
            args.event_lora_targets = (
                ELORA_V2_DEFAULT_TARGETS if is_elora_v2_variant(args.event_lora_variant) else ("v",)
            )
    logging.info("Event-LoRA targets: %s", ",".join(args.event_lora_targets) or "none")

    model_gen = OSEDiffEventFiLMGen(args)
    model_reg = OSEDiffEventFiLMReg(args=args, accelerator=accelerator)
    model_reg.set_shared_event_encoder(
        model_gen.event_encoder, model_gen.event_lora_config
    )

    resume_checkpoint = None
    start_epoch = 0
    global_step = 0
    if resume_path is not None:
        logging.info(f"[Resume] Loading checkpoint: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location="cpu")
        if resume_checkpoint.get("event_regularization_mode") != "differentiable_delta_and_head_l2_v2":
            raise ValueError(
                "Legacy regularization checkpoint cannot resume optimizer state. "
                "Use --init_from_event_checkpoint with a new output directory instead."
            )
        for key, runtime in (
            ("train_unet_lora_active_parts", args.unet_lora_active_parts),
            ("train_unet_lora_trainable_parts", args.unet_lora_trainable_parts),
        ):
            if key in resume_checkpoint and tuple(resume_checkpoint[key]) != tuple(runtime):
                raise ValueError(f"Resume ordinary LoRA policy mismatch at {key}: checkpoint={resume_checkpoint[key]}, runtime={runtime}")
        model_gen.load_event_checkpoint(resume_checkpoint)
        reg_state = resume_checkpoint.get("additional_info", {}).get("reg_checkpoint", {})
        if reg_state:
            model_reg.load_ckpt(reg_state, strict_config=True)
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        global_step = int(resume_checkpoint.get("global_step", 0))
    elif args.init_from_event_checkpoint is not None:
        logging.info(f"[Init] Loading Event-FiLM checkpoint without optimizer/step resume: {args.init_from_event_checkpoint}")
        init_checkpoint = torch.load(args.init_from_event_checkpoint, map_location="cpu")
        model_gen.load_event_checkpoint(init_checkpoint, migrate_targets=True)
        reg_state = init_checkpoint.get("additional_info", {}).get("reg_checkpoint", {})
        if reg_state:
            model_reg.load_ckpt(reg_state, strict_config=False, migrate_targets=True)
    else:
        logging.info(f"[Stage1] Loading full Stage1 checkpoint: {args.stage1_checkpoint}")
        stage1_checkpoint = model_gen.load_stage1_full(args.stage1_checkpoint)
        reg_state = stage1_checkpoint.get("additional_info", {}).get("reg_checkpoint", {})
        if reg_state:
            model_reg.load_ckpt(reg_state, strict_config=False)

    model_gen.set_train_stage(args.stage)
    model_reg.set_train()

    if args.enable_xformers_memory_efficient_attention:
        if not is_xformers_available():
            raise ValueError("xformers is not available.")
        model_gen.unet.enable_xformers_memory_efficient_attention()
        model_reg.unet_fix.enable_xformers_memory_efficient_attention()
        model_reg.unet_update.enable_xformers_memory_efficient_attention()
    if args.gradient_checkpointing:
        model_gen.unet.enable_gradient_checkpointing()
        model_reg.unet_fix.enable_gradient_checkpointing()
        model_reg.unet_update.enable_gradient_checkpointing()

    is_v2 = is_elora_v2_config(model_gen.event_lora_config)
    param_groups = []
    if is_v2:
        event_up_params, event_core_params = model_gen.get_elora_v2_param_groups()
        lora_params = model_gen.get_lora_params()
        if event_up_params:
            param_groups.append({
                "params": event_up_params,
                "lr": args.learning_rate_event_up,
                "weight_decay": 0.0,
            })
        if event_core_params:
            param_groups.append({
                "params": event_core_params,
                "lr": args.learning_rate_event,
                "weight_decay": args.elora_weight_decay,
            })
        if lora_params:
            param_groups.append({
                "params": lora_params,
                "lr": args.learning_rate_lora,
                "weight_decay": args.adam_weight_decay,
            })
    else:
        event_params = model_gen.get_event_params()
        lora_params = model_gen.get_lora_params()
        if event_params:
            param_groups.append({"params": event_params, "lr": args.learning_rate_event})
        if lora_params:
            param_groups.append({"params": lora_params, "lr": args.learning_rate_lora})
    if not param_groups:
        raise RuntimeError("No trainable generator parameters found.")

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    reg_params = [p for p in model_reg.parameters() if p.requires_grad]
    optimizer_reg = torch.optim.AdamW(
        reg_params,
        lr=args.learning_rate_reg,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )
    lr_scheduler_reg = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer_reg,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    dataset_train = SDEEventFilmDataset(split="train", args=args)
    dl_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.pin_memory,
    )
    net_lpips = lpips.LPIPS(net="vgg").cuda()
    net_lpips.requires_grad_(False)

    model_gen, model_reg, optimizer, optimizer_reg, dl_train, lr_scheduler, lr_scheduler_reg, net_lpips = accelerator.prepare(
        model_gen, model_reg, optimizer, optimizer_reg, dl_train, lr_scheduler, lr_scheduler_reg, net_lpips
    )

    if resume_checkpoint is not None and not args.resume_ignore_mismatch:
        for key, obj, label in [
            ("optimizer_state_dict", optimizer, "optimizer"),
            ("lr_scheduler_state_dict", lr_scheduler, "lr_scheduler"),
            ("optimizer_reg_state_dict", optimizer_reg, "optimizer_reg"),
            ("lr_scheduler_reg_state_dict", lr_scheduler_reg, "lr_scheduler_reg"),
        ]:
            if key in resume_checkpoint:
                try:
                    obj.load_state_dict(resume_checkpoint[key])
                    logging.info(f"[Resume] Loaded {label} state.")
                except Exception as exc:
                    raise RuntimeError(f"[Resume] Cannot restore {label} state; optimizer groups must match: {exc}") from exc

    # 共享一个 GradScaler；optimizer wrapper 的各自 update 由统一 AMP 控制器接管。
    active_optimizers = {"generator": optimizer}
    active_schedulers = {"generator": lr_scheduler}
    if args.lambda_vsd_lora > 0:
        active_optimizers["regularizer"] = optimizer_reg
        active_schedulers["regularizer"] = lr_scheduler_reg
    amp_steps = MultiOptimizerAMP(
        accelerator, active_optimizers, active_schedulers, args.max_grad_norm,
        set_grads_to_none=args.set_grads_to_none,
        parameter_names={id(p): f"{label}.{name}"
                         for label, model in (("generator", model_gen), ("regularizer", model_reg))
                         for name, p in model.named_parameters()},
    )
    if resume_checkpoint is not None and not args.resume_ignore_mismatch:
        amp_steps.restore(resume_checkpoint, fallback_step=global_step)

    if accelerator.is_main_process:
        tracker_config = {k: str(v) if isinstance(v, tuple) else v for k, v in vars(args).items()}
        initialize_training_tracker(accelerator, args, logging_dir, tracker_config)
        logging.info("=" * 60)
        for k, v in sorted(vars(args).items()):
            logging.info(f"{k}: {v}")
        logging.info("=" * 60)

    rgb_deg_cfg = RGBDegradationConfig(
        enabled=is_v2 and not args.disable_rgb_degradation,
        prob_start=args.rgb_deg_prob_start,
        prob_end=args.rgb_deg_prob_end,
    )
    val_dataset = None
    if args.val_every > 0 and args.scene_split and accelerator.is_main_process:
        val_args = argparse.Namespace(**vars(args))
        val_args.scene_subset = args.val_scene_subset
        val_dataset = SDEEventFilmDataset(split="test", args=val_args, root_dir=args.train_data_root)
        logging.info(
            "[Val] Enabled scene-disjoint validation (%s): %d frames, eval cap=%d every %d steps.",
            args.val_scene_subset, len(val_dataset), args.val_max_samples, args.val_every,
        )

    def _run_quick_validation(step_num):
        if val_dataset is None or not accelerator.is_main_process:
            return {}
        unwrapped = accelerator.unwrap_model(model_gen)
        was_unet_train = unwrapped.unet.training
        was_enc_train = unwrapped.event_encoder.training
        unwrapped.unet.eval()
        unwrapped.event_encoder.eval()
        device = next(unwrapped.unet.parameters()).device
        dtype = next(unwrapped.unet.parameters()).dtype
        val_t = sample_shared_timestep(args.generator_train_timestep, device)
        count = min(len(val_dataset), max(int(args.val_max_samples), 1))
        stride_idx = max(1, len(val_dataset) // count)
        indices = list(range(0, len(val_dataset), stride_idx))[:count]
        psnr_sums = {"correct": 0.0, "zero": 0.0, "shuffled": 0.0}
        active_diff_sum, inactive_diff_sum = 0.0, 0.0
        with torch.no_grad():
            for i in indices:
                sample = val_dataset[i]
                donor = val_dataset[(i + max(1, len(val_dataset) // 2)) % len(val_dataset)]
                x_v = sample["conditioning_pixel_values"].unsqueeze(0).to(device=device, dtype=dtype)
                gt_v = sample["output_pixel_values"].unsqueeze(0).to(device=device, dtype=torch.float32)
                ev_c = sample["events"].unsqueeze(0).to(device=device, dtype=dtype)
                ev_z = torch.zeros_like(ev_c)
                ev_s = donor["events"].unsqueeze(0).to(device=device, dtype=dtype)
                if ev_s.shape[-2:] != ev_c.shape[-2:]:
                    ev_s = F.interpolate(ev_s, size=ev_c.shape[-2:], mode="nearest")
                val_batch = {"prompt": [args.fixed_prompt], "neg_prompt": [args.neg_prompt]}
                preds = {}
                for mode_name, ev_in in (("correct", ev_c), ("zero", ev_z), ("shuffled", ev_s)):
                    pred_v, _, _, _ = unwrapped(x_v, ev_in, val_t, batch=val_batch)
                    pred_01 = (pred_v.float().clamp(-1, 1) + 1.0) * 0.5
                    gt_01 = (gt_v.clamp(-1, 1) + 1.0) * 0.5
                    mse = F.mse_loss(pred_01, gt_01).clamp_min(1e-10)
                    psnr_sums[mode_name] += float((-10.0 * torch.log10(mse)).item())
                    preds[mode_name] = pred_01
                diff_255 = (preds["correct"] - preds["zero"]).abs().mean(dim=1, keepdim=True) * 255.0
                act_mask = (ev_c.float().abs().sum(dim=1, keepdim=True) > 0)
                if act_mask.any():
                    active_diff_sum += float(diff_255[act_mask].mean().item())
                if (~act_mask).any():
                    inactive_diff_sum += float(diff_255[~act_mask].mean().item())
        if was_unet_train:
            unwrapped.unet.train()
        if was_enc_train:
            unwrapped.event_encoder.train()
        n = float(max(len(indices), 1))
        val_metrics = {
            "val/psnr_correct": psnr_sums["correct"] / n,
            "val/psnr_zero": psnr_sums["zero"] / n,
            "val/psnr_shuffled": psnr_sums["shuffled"] / n,
            "val/psnr_gain_vs_zero": (psnr_sums["correct"] - psnr_sums["zero"]) / n,
            "val/active_diff_255": active_diff_sum / n,
            "val/inactive_diff_255": inactive_diff_sum / n,
        }
        logging.info(
            "[Val step=%d] PSNR correct=%.3f zero=%.3f shuffled=%.3f (gain=%+.3f dB) | "
            "diff255 active=%.3f inactive=%.3f",
            step_num,
            val_metrics["val/psnr_correct"],
            val_metrics["val/psnr_zero"],
            val_metrics["val/psnr_shuffled"],
            val_metrics["val/psnr_gain_vs_zero"],
            val_metrics["val/active_diff_255"],
            val_metrics["val/inactive_diff_255"],
        )
        return val_metrics

    progress_bar = tqdm(
        range(args.max_train_steps),
        initial=global_step,
        desc=f"Stage{args.stage}",
        disable=not accelerator.is_local_main_process,
    )
    total_start = time.time()
    last_update_time = time.time()
    epoch_loss_sum, epoch_loss_count = 0.0, 0

    for epoch in range(start_epoch, args.num_training_epochs):
        logging.info(f"--- Epoch {epoch} started ---")
        for _, batch in enumerate(dl_train):
            with accelerator.accumulate(model_gen, model_reg):
                x_src = batch["conditioning_pixel_values"]
                x_tgt = batch["output_pixel_values"]
                events = batch["events"]
                require_finite(accelerator, [("input", x_src), ("gt", x_tgt), ("events", events)],
                               phase="input", step=global_step + 1, batch=batch)
                bsz = x_src.shape[0]
                batch["prompt"] = [args.fixed_prompt] * bsz
                batch["neg_prompt"] = [args.neg_prompt] * bsz
                shared_timestep = sample_shared_timestep(args.generator_train_timestep, x_src.device)

                if is_v2 and args.shuffled_event_prob > 0:
                    events_in, shuffled_mask = make_shuffled_or_noise_events(events, args.shuffled_event_prob)
                else:
                    events_in = events
                    shuffled_mask = torch.zeros(bsz, device=x_src.device, dtype=torch.bool)

                if rgb_deg_cfg.enabled:
                    x_src_in, deg_applied = apply_event_guided_rgb_degradation(
                        x_src,
                        events,
                        rgb_deg_cfg,
                        step=global_step,
                        max_steps=args.max_train_steps,
                        skip_mask=shuffled_mask,
                    )
                else:
                    x_src_in = x_src
                    deg_applied = torch.zeros(bsz, device=x_src.device, dtype=torch.bool)

                x_pred, latents_pred, prompt_embeds, neg_prompt_embeds = model_gen(
                    x_src_in, events_in, shared_timestep, batch=batch
                )
                loss_l2 = F.mse_loss(x_pred.float(), x_tgt.float(), reduction="mean") * args.lambda_l2
                loss_lpips = net_lpips(x_pred.float(), x_tgt.float()).mean() * args.lambda_lpips
                if is_v2:
                    # 仅对未错位样本计算事件活跃区归一化重建+梯度损失。
                    clean_mask = ~shuffled_mask
                    if clean_mask.any() and args.lambda_ev_focus != 0:
                        loss_edge = active_normalized_event_loss(
                            x_pred[clean_mask],
                            x_tgt[clean_mask],
                            events[clean_mask],
                            tau=args.ev_focus_tau,
                            dilate_kernel=args.ev_focus_dilate,
                        ) * args.lambda_ev_focus
                    else:
                        loss_edge = x_pred.new_zeros((), dtype=torch.float32)
                    if args.lambda_shuffled_gate != 0 and shuffled_mask.any():
                        loss_shuffled_gate = shuffled_gate_rejection_loss(
                            accelerator.unwrap_model(model_gen).unet, shuffled_mask
                        ) * args.lambda_shuffled_gate
                    else:
                        loss_shuffled_gate = x_pred.new_zeros((), dtype=torch.float32)
                    if args.lambda_luma != 0:
                        loss_luma = low_freq_luma_loss(x_pred, x_tgt) * args.lambda_luma
                    else:
                        loss_luma = x_pred.new_zeros((), dtype=torch.float32)
                    if args.lambda_quiet != 0 and clean_mask.any():
                        loss_quiet = quiet_region_anchor_loss(
                            x_pred[clean_mask],
                            x_tgt[clean_mask],
                            events[clean_mask],
                            deadzone=args.elora_activity_deadzone,
                        ) * args.lambda_quiet
                    else:
                        loss_quiet = x_pred.new_zeros((), dtype=torch.float32)
                    smooth_reg = mod_reg = x_pred.new_zeros((), dtype=torch.float32)
                else:
                    loss_edge = event_edge_loss(x_pred.float(), x_tgt.float(), events.float()) * args.lambda_edge
                    loss_shuffled_gate = x_pred.new_zeros((), dtype=torch.float32)
                    loss_luma = x_pred.new_zeros((), dtype=torch.float32)
                    loss_quiet = x_pred.new_zeros((), dtype=torch.float32)
                    if args.lambda_smooth != 0 or args.lambda_mod != 0:
                        smooth_reg, mod_reg = collect_event_lora_regularization(
                            accelerator.unwrap_model(model_gen).unet,
                            device=x_src.device,
                            compute_smooth=args.lambda_smooth != 0,
                            compute_mod=args.lambda_mod != 0,
                        )
                    else:
                        smooth_reg = mod_reg = x_pred.new_zeros((), dtype=torch.float32)
                loss_smooth = smooth_reg * args.lambda_smooth
                loss_mod = mod_reg * args.lambda_mod
                loss = (
                    loss_l2
                    + loss_lpips
                    + loss_edge
                    + loss_shuffled_gate
                    + loss_luma
                    + loss_quiet
                    + loss_smooth
                    + loss_mod
                )

                reg_runner = model_reg.module if hasattr(model_reg, "module") else model_reg
                if args.lambda_vsd > 0:
                    loss_kl = reg_runner.distribution_matching_loss(
                        latents=latents_pred,
                        prompt_embeds=prompt_embeds,
                        neg_prompt_embeds=neg_prompt_embeds,
                        timesteps=shared_timestep,
                        cfg_vsd=args.cfg_vsd,
                        events=events_in,
                    ) * args.lambda_vsd
                    loss = loss + loss_kl
                else:
                    loss_kl = torch.zeros((), device=x_src.device)

                if args.lambda_vsd_lora > 0:
                    loss_d = reg_runner.diff_loss(
                        latents=latents_pred,
                        prompt_embeds=prompt_embeds,
                        timesteps=shared_timestep,
                        events=events_in,
                    ) * args.lambda_vsd_lora
                else:
                    loss_d = torch.zeros((), device=x_src.device)

                require_finite(accelerator, [
                    ("prediction", x_pred), ("latent", latents_pred), ("total", loss),
                    ("l2", loss_l2), ("lpips", loss_lpips), ("edge", loss_edge),
                    ("shuffled_gate", loss_shuffled_gate),
                    ("smooth", loss_smooth), ("mod", loss_mod), ("vsd", loss_kl),
                    ("regularizer_diff", loss_d),
                ], phase="forward", step=global_step + 1, batch=batch)
                accelerator.backward(loss)
                clear_event_feats_for_all_event_lora(accelerator.unwrap_model(model_gen).unet)
                for _, module in iter_event_lora_modules(accelerator.unwrap_model(model_gen).unet):
                    module.clear_regularization_cache()
                if args.lambda_vsd_lora > 0:
                    accelerator.backward(loss_d)
                    clear_event_feats_for_all_event_lora(accelerator.unwrap_model(model_reg).unet_update)
                    for _, module in iter_event_lora_modules(accelerator.unwrap_model(model_reg).unet_update):
                        module.clear_regularization_cache()
                # 所有 backward 使用相同 scale；完整累积结束才解缩放、裁剪及独立跳步。
                if accelerator.sync_gradients:
                    amp_logs = amp_steps.step(step=global_step + 1, batch=batch)

            if accelerator.sync_gradients:
                now = time.time()
                s_per_step = now - last_update_time
                last_update_time = now
                global_step += 1
                progress_bar.update(1)
                eta_seconds = s_per_step * max(args.max_train_steps - global_step, 0)
                elapsed = now - total_start

                if accelerator.is_main_process:
                    debug_stats = accelerator.unwrap_model(model_gen).debug_stats()
                    logs = {
                        "time/s_per_step": s_per_step,
                        "time/eta_seconds": eta_seconds,
                        "loss/total": loss.detach().item(),
                        "loss/l2": loss_l2.detach().item(),
                        "loss/lpips": loss_lpips.detach().item(),
                        "loss/edge": loss_edge.detach().item(),
                        "loss/shuffled_gate": loss_shuffled_gate.detach().item(),
                        "loss/luma": loss_luma.detach().item(),
                        "loss/quiet": loss_quiet.detach().item(),
                        "loss/smooth": loss_smooth.detach().item(),
                        "loss/mod": loss_mod.detach().item(),
                        "loss/vsd": loss_kl.detach().item(),
                        "loss/regularizer_diff": loss_d.detach().item(),
                        "train/rgb_deg_prob": rgb_deg_cfg.prob_at_step(global_step, args.max_train_steps),
                        "train/rgb_deg_applied_frac": float(deg_applied.float().mean().item()),
                    }
                    logs.update(amp_logs)
                    logs.update({f"event_lora/{k}": v for k, v in debug_stats.items()})
                    logs["event_lora/variant_id"] = {
                        "film_affine": 0,
                        "film": 0,
                        "cbam_lowrank_residual": 1,
                        "cbam_output_gate": 2,
                        "residual_cross_attn": 3,
                        "residual_cross_attn_bax": 4,
                        "elora_v2": 5,
                        "decoupled_zero_attn": 5,
                    }[args.event_lora_variant]
                    if args.val_every > 0 and global_step % args.val_every == 0:
                        logs.update(_run_quick_validation(global_step))
                    progress_bar.set_postfix({
                        "loss": f"{logs['loss/total']:.4f}",
                        "eta": format_duration(eta_seconds),
                    })
                    log_training_metrics(accelerator, args, logs, step=global_step)
                    if global_step % 10 == 0:
                        logging.info(
                            f"step={global_step} | loss={logs['loss/total']:.6f} | "
                            f"scale={logs['amp/loss_scale']:g} | "
                            f"skipped(gen/reg)={logs['amp/generator_skipped_steps']}/"
                            f"{logs.get('amp/regularizer_skipped_steps', 0)} | "
                            f"elapsed={format_duration(elapsed)} | eta={format_duration(eta_seconds)}"
                        )
                    if global_step % args.checkpointing_steps == 0:
                        outf = os.path.join(args.output_dir, "checkpoints", f"model_{global_step}.pkl")
                        accelerator.unwrap_model(model_gen).save_model(
                            outf,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            optimizer_reg=optimizer_reg,
                            lr_scheduler_reg=lr_scheduler_reg,
                            scaler=amp_steps.scaler,
                            global_step=global_step,
                            epoch=epoch,
                            stage=args.stage,
                            timestep_config={
                                "generator_train_timestep": args.generator_train_timestep,
                                "regularizer_train_timestep": args.regularizer_train_timestep,
                            },
                            additional_info={
                                "amp_training_state": amp_steps.state_dict(),
                                "reg_checkpoint": accelerator.unwrap_model(model_reg).checkpoint_state(),
                                "event_active_bins": {
                                    "clora": args.clora_event_active_bins,
                                    "rgb_event_encoder": args.rgb_event_active_bins,
                                    "total_channels": args.event_bins,
                                },
                            },
                        )
                        logging.info(f"[Checkpoint] Saved: {outf}")
                    epoch_loss_sum += logs["loss/total"]
                    epoch_loss_count += 1

            if global_step >= args.max_train_steps:
                break
        avg_loss = epoch_loss_sum / max(epoch_loss_count, 1)
        logging.info(f"--- Epoch {epoch} finished | global_step={global_step} | avg_loss={avg_loss:.6f} ---")
        if global_step >= args.max_train_steps:
            break

    if accelerator.is_main_process:
        final_path = os.path.join(args.output_dir, "checkpoints", "model_final.pkl")
        accelerator.unwrap_model(model_gen).save_model(
            final_path,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            optimizer_reg=optimizer_reg,
            lr_scheduler_reg=lr_scheduler_reg,
            scaler=amp_steps.scaler,
            global_step=global_step,
            epoch=epoch,
            stage=args.stage,
            timestep_config={
                "generator_train_timestep": args.generator_train_timestep,
                "regularizer_train_timestep": args.regularizer_train_timestep,
            },
            additional_info={
                "amp_training_state": amp_steps.state_dict(),
                "reg_checkpoint": accelerator.unwrap_model(model_reg).checkpoint_state(),
                "event_active_bins": {
                    "clora": args.clora_event_active_bins,
                    "rgb_event_encoder": args.rgb_event_active_bins,
                    "total_channels": args.event_bins,
                },
            },
        )
        logging.info(f"[Final] Saved: {final_path}")
    finish_training_tracker(accelerator, args)
    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args())
