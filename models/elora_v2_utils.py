"""ELoRA v2 安装、空间尺寸 Hook 注入、参数分组与状态工具。"""

import torch

from models.elora_v2 import (
    DecoupledEventLoRAWrapper,
    ELORA_V2_TARGET_SUFFIXES,
)
from models.event_lora_utils import get_parent_module


# SD 2.1 UNet block 名称到相对输入图像下采样倍率的静态映射。
_BLOCK_PREFIX_TO_STRIDE = {
    "down_blocks.0.": "s8",
    "down_blocks.1.": "s16",
    "down_blocks.2.": "s32",
    "down_blocks.3.": "s64",
    "mid_block.": "s64",
    "up_blocks.0.": "s64",
    "up_blocks.1.": "s32",
    "up_blocks.2.": "s16",
    "up_blocks.3.": "s8",
}


def infer_stride_key_from_module_name(module_name):
    for prefix, stride_key in _BLOCK_PREFIX_TO_STRIDE.items():
        if module_name.startswith(prefix):
            return stride_key
    return None


def iter_elora_v2_modules(model):
    for name, module in model.named_modules():
        if isinstance(module, DecoupledEventLoRAWrapper):
            yield name, module


def _match_target(module_name, targets):
    for target in targets:
        suffix = ELORA_V2_TARGET_SUFFIXES[target]
        if module_name.endswith(suffix) and (
            module_name == suffix or module_name[-len(suffix) - 1] == "."
        ):
            # 跳过 cross-attention (attn2)；仅匹配 Transformer2DModel 自身 proj 或 attn1。
            if ".attn2." in module_name:
                return None
            return target
    return None


def _parent_transformer_path(module_name):
    """提取包含该层的 Transformer2DModel 路径（例如 down_blocks.0.attentions.0）。"""
    parts = module_name.split(".")
    for idx, part in enumerate(parts):
        if part == "attentions" and idx + 1 < len(parts):
            return ".".join(parts[: idx + 2])
    # 兼容轻量单测 FakeUNet（无 attentions.<idx> 层级时退回首个子 block）。
    if len(parts) >= 2 and parts[0] in {"down_blocks", "up_blocks"}:
        return ".".join(parts[:2])
    if parts[0] == "mid_block":
        return "mid_block"
    return None


def _get_module_by_path(root, path):
    curr = root
    for part in path.split("."):
        curr = curr[int(part)] if part.isdigit() else getattr(curr, part)
    return curr


def _attach_spatial_hooks(unet, transformer_to_wrappers):
    """在每个父 Transformer2DModel 上注册 hook，透传精确 (H, W) 给子 ELoRA v2。"""
    existing = getattr(unet, "_elora_v2_spatial_hooks", None)
    if existing:
        for handle in existing:
            handle.remove()
    handles = []
    for parent_path, wrappers in transformer_to_wrappers.items():
        if not parent_path:
            continue
        parent_module = _get_module_by_path(unet, parent_path)

        def _pre_hook(_mod, inputs, _wrappers=wrappers):
            if not inputs:
                return
            first = inputs[0]
            if isinstance(first, torch.Tensor) and first.dim() == 4:
                hw = (int(first.shape[-2]), int(first.shape[-1]))
                for wrapper in _wrappers:
                    wrapper.set_spatial_hw(hw)

        def _post_hook(_mod, _inputs, _output, _wrappers=wrappers):
            for wrapper in _wrappers:
                wrapper.clear_spatial_hw()

        handles.append(parent_module.register_forward_pre_hook(_pre_hook))
        handles.append(parent_module.register_forward_hook(_post_hook))
    unet._elora_v2_spatial_hooks = handles
    return handles


def install_elora_v2(unet, config, event_channels_by_stride):
    """
    在 UNet 指定 stride 与目标投影上安装 DecoupledEventLoRAWrapper。

    不会拆解或修改原 PEFT LoRA 层，只在外层包裹并挂载空间尺寸 hook。
    """
    targets = tuple(config.targets)
    allowed_strides = set(config.strides)
    block_scope = str(getattr(config, "block_scope", "all")).strip().lower()
    existing = list(iter_elora_v2_modules(unet))
    if existing:
        existing_targets = {m.projection for _, m in existing}
        if existing_targets != set(targets):
            raise ValueError(
                f"ELoRA v2 already installed for {sorted(existing_targets)}; cannot switch to {targets}."
            )
        return 0, [name for name, _ in existing]

    if not targets:
        return 0, []

    candidates = []
    for name, module in list(unet.named_modules()):
        if isinstance(module, DecoupledEventLoRAWrapper):
            continue
        # 跳过已经处于 wrapper 内部或 PEFT 内部的子模块（如 base_layer / lora_A）。
        if any(token in name for token in (".base_layer", ".lora_A", ".lora_B", ".wrapped", ".event_branch")):
            continue
        target = _match_target(name, targets)
        if target is None:
            continue
        if block_scope == "decoder" and not name.startswith("up_blocks."):
            continue
        if block_scope == "encoder" and not name.startswith("down_blocks."):
            continue
        stride_key = infer_stride_key_from_module_name(name)
        if stride_key not in allowed_strides:
            continue
        if stride_key not in event_channels_by_stride:
            raise ValueError(
                f"EventEncoderV2 missing stride={stride_key} required by {name}; "
                f"available={sorted(event_channels_by_stride)}."
            )
        candidates.append((name, module, target, stride_key))

    if not candidates:
        raise ValueError(
            f"No UNet modules matched ELoRA v2 targets={targets} at strides={sorted(allowed_strides)}."
        )
    found_targets = {item[2] for item in candidates}
    if found_targets != set(targets):
        raise ValueError(
            f"Missing ELoRA v2 targets={sorted(set(targets) - found_targets)} at strides={sorted(allowed_strides)}."
        )

    replaced_names = []
    transformer_to_wrappers = {}
    for name, module, target, stride_key in candidates:
        parent, attr = get_parent_module(unet, name)
        wrapper = DecoupledEventLoRAWrapper(
            wrapped_module=module,
            config=config,
            event_channels=event_channels_by_stride[stride_key],
            stride_key=stride_key,
            projection=target,
        )
        # 保持与原层相同的设备与精度。
        try:
            ref_param = next(module.parameters())
            wrapper.event_branch.to(device=ref_param.device, dtype=ref_param.dtype)
        except StopIteration:
            pass
        if attr.isdigit():
            parent[int(attr)] = wrapper
        else:
            setattr(parent, attr, wrapper)
        replaced_names.append(name)
        t_path = _parent_transformer_path(name)
        transformer_to_wrappers.setdefault(t_path, []).append(wrapper)

    _attach_spatial_hooks(unet, transformer_to_wrappers)
    return len(replaced_names), replaced_names


def set_elora_v2_trainable(unet, train_event_branch=True):
    """仅控制 ELoRA v2 的 event_branch；完全不触碰 wrapped 内的 base 或 PEFT 普通 LoRA。"""
    for _, module in iter_elora_v2_modules(unet):
        module.event_branch.requires_grad_(bool(train_event_branch))


def get_elora_v2_param_groups(unet, event_encoder):
    """
    返回 LoRA+ 风格的两组独立事件参数：
    - event_up: 所有 ELoRA v2 的 lora_up_ev（零初始化升维矩阵，可用更高 lr 快速冷启动）
    - event_core: ZeroPreservingEventEncoder + lora_down_ev + q_norm + cross_attn + out_reduce + gate_net
    """
    event_up = []
    event_core = [p for p in event_encoder.parameters() if p.requires_grad]
    seen = {id(p) for p in event_core}
    for _, wrapper in iter_elora_v2_modules(unet):
        for pname, param in wrapper.event_branch.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if pname.startswith("lora_up_ev."):
                event_up.append(param)
            else:
                event_core.append(param)
    return event_up, event_core


def elora_v2_state_keys():
    return ("event_branch.",)


def collect_elora_v2_gates(unet):
    """收集最近一次 forward 中可反传的门控张量，供错位事件拒止损失使用。"""
    gates = []
    for _, wrapper in iter_elora_v2_modules(unet):
        if wrapper.last_gate is not None:
            gates.append(wrapper.last_gate)
    return gates


def collect_elora_v2_deltas(unet):
    """收集最近一次 forward 中可反传的事件残差张量，用于直接约束错位事件输出归零。"""
    deltas = []
    for _, wrapper in iter_elora_v2_modules(unet):
        if wrapper.last_delta is not None:
            deltas.append(wrapper.last_delta)
    return deltas
