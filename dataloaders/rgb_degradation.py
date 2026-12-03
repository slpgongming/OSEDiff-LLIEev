"""事件区定向低光 RGB 退化增广（解决激活普通 LoRA 时事件分支模态懒惰）。

思路：
在训练 ELoRA v2 时，以可控概率 p(step) 仅对低光 RGB 输入 x_src 施加局部物理低光退化
（压暗、轻度高斯模糊擦除弱边缘、泊松-高斯传感器噪声），同时保持 events 与 GT 绝对不变。
退化掩码偏向事件活跃区域及其局部邻域，从而打破冻结 Stage 1 普通 LoRA 在训练集上的记忆，
迫使 ELoRA v2 仅靠事件轮廓恢复缺失结构，而不去抢全局提亮的活。
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RGBDegradationConfig:
    enabled: bool = True
    prob_start: float = 0.7
    prob_end: float = 0.3
    # 彻底关闭压暗（1.0），仅施加均值守恒的高频模糊擦边与噪声，防止诱导全局亮度偏移。
    darken_min: float = 1.0
    darken_max: float = 1.0
    blur_prob: float = 0.95
    blur_sigma_min: float = 1.2
    blur_sigma_max: float = 3.0
    noise_prob: float = 0.8
    shot_noise_max: float = 0.03
    read_noise_max: float = 0.025
    event_bias_prob: float = 0.85
    patch_min_frac: float = 0.15
    patch_max_frac: float = 0.35
    event_density_deadzone: float = 0.5
    preserve_local_mean: bool = True

    def prob_at_step(self, step, max_steps):
        if not self.enabled:
            return 0.0
        if max_steps <= 1:
            return float(self.prob_start)
        progress = min(max(float(step) / float(max_steps), 0.0), 1.0)
        return float(self.prob_start + (self.prob_end - self.prob_start) * progress)


def _gaussian_kernel_2d(sigma, device, dtype):
    radius = max(1, int(math.ceil(2.5 * float(sigma))))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / max(float(sigma), 1e-4)).pow(2))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-8)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.to(dtype=dtype)


def _apply_gaussian_blur(img_01, sigma):
    """对单张 [1, C, H, W] 图像施加反射填充高斯模糊。"""
    kernel = _gaussian_kernel_2d(sigma, img_01.device, img_01.dtype)
    radius = kernel.shape[-1] // 2
    channels = img_01.shape[1]
    weight = kernel.view(1, 1, kernel.shape[0], kernel.shape[1]).expand(channels, 1, -1, -1)
    padded = F.pad(img_01, (radius, radius, radius, radius), mode="reflect")
    return F.conv2d(padded, weight, groups=channels)


def _sample_uniform(low, high, generator, device):
    u = torch.rand((), generator=generator, device=device).item()
    return float(low + (high - low) * u)


def _build_local_mask(event_activity_hw, config, generator):
    """
    构造 [1, 1, H, W] 软局部退化掩码，优先覆盖事件活跃区，
    避免纯全局退化让 ELoRA 去替代普通 LoRA 的全局曝光功能。
    """
    _, _, height, width = event_activity_hw.shape
    device = event_activity_hw.device

    patch_h = max(8, int(round(height * _sample_uniform(config.patch_min_frac, config.patch_max_frac, generator, device))))
    patch_w = max(8, int(round(width * _sample_uniform(config.patch_min_frac, config.patch_max_frac, generator, device))))
    patch_h = min(patch_h, height)
    patch_w = min(patch_w, width)

    use_event_center = (
        event_activity_hw.max().item() > 0
        and _sample_uniform(0.0, 1.0, generator, device) < config.event_bias_prob
    )
    if use_event_center:
        # 优先在超过暗电流死区的高密强边缘区域采样中心点，避免被全图暗电流底噪分散。
        local_density = F.avg_pool2d(event_activity_hw.float(), kernel_size=9, stride=1, padding=4)
        dense_weights = F.relu(local_density - float(config.event_density_deadzone)).reshape(-1)
        if dense_weights.sum().item() <= 0:
            dense_weights = event_activity_hw.reshape(-1).float().clamp_min(0.0)
        total = dense_weights.sum().item()
        if total > 0:
            probs = dense_weights / total
            idx = int(torch.multinomial(probs, 1, generator=generator).item())
            cy, cx = divmod(idx, width)
            top = max(0, min(height - patch_h, cy - patch_h // 2))
            left = max(0, min(width - patch_w, cx - patch_w // 2))
        else:
            top = int(_sample_uniform(0, max(height - patch_h, 1), generator, device))
            left = int(_sample_uniform(0, max(width - patch_w, 1), generator, device))
    else:
        top = int(_sample_uniform(0, max(height - patch_h, 1), generator, device))
        left = int(_sample_uniform(0, max(width - patch_w, 1), generator, device))

    mask = torch.zeros((1, 1, height, width), device=device, dtype=torch.float32)
    mask[:, :, top : top + patch_h, left : left + patch_w] = 1.0
    mask = _apply_gaussian_blur(mask, sigma=3.0).clamp(0.0, 1.0)
    return mask


def apply_event_guided_rgb_degradation(
    x_src,
    events,
    config,
    *,
    step=0,
    max_steps=1,
    skip_mask=None,
    generator=None,
):
    """
    对批量低光输入 x_src ([-1, 1], [B, 3, H, W]) 施加事件区定向低光退化。

    参数：
        x_src: [-1, 1] 低光 RGB 图像张量（不原地修改）。
        events: [B, C_ev, H, W] 对齐事件张量，仅用于确定活跃区域，绝不修改。
        config: RGBDegradationConfig。
        skip_mask: 可选 [B] 布尔张量，为 True 的样本跳过退化（例如错位事件拒止样本）。
    返回：
        (degraded_x_src, applied_flags)
    """
    prob = config.prob_at_step(step, max_steps)
    bsz = x_src.shape[0]
    applied = torch.zeros(bsz, device=x_src.device, dtype=torch.bool)
    if prob <= 0.0:
        return x_src, applied

    orig_dtype = x_src.dtype
    out = x_src.float().clone()
    ev_act = events.detach().float().abs().sum(dim=1, keepdim=True)
    if ev_act.shape[-2:] != x_src.shape[-2:]:
        ev_act = F.adaptive_max_pool2d(ev_act, output_size=x_src.shape[-2:])

    for idx in range(bsz):
        if skip_mask is not None and bool(skip_mask[idx].item()):
            continue
        if _sample_uniform(0.0, 1.0, generator, x_src.device) >= prob:
            continue

        img_01 = ((out[idx : idx + 1] + 1.0) * 0.5).clamp(0.0, 1.0)
        mask = _build_local_mask(ev_act[idx : idx + 1], config, generator)

        degraded = img_01
        darken = _sample_uniform(config.darken_min, config.darken_max, generator, x_src.device)
        if darken != 1.0:
            degraded = degraded * darken

        if _sample_uniform(0.0, 1.0, generator, x_src.device) < config.blur_prob:
            sigma = _sample_uniform(config.blur_sigma_min, config.blur_sigma_max, generator, x_src.device)
            degraded = _apply_gaussian_blur(degraded, sigma)

        if _sample_uniform(0.0, 1.0, generator, x_src.device) < config.noise_prob:
            shot_s = _sample_uniform(0.0, config.shot_noise_max, generator, x_src.device)
            read_s = _sample_uniform(0.0, config.read_noise_max, generator, x_src.device)
            noise_std = torch.sqrt(degraded.clamp_min(0.0) * (shot_s ** 2) + (read_s ** 2) + 1e-12)
            noise = torch.randn(
                degraded.shape,
                generator=generator,
                device=degraded.device,
                dtype=degraded.dtype,
            ) * noise_std
            degraded = (degraded + noise).clamp(0.0, 1.0)

        if getattr(config, "preserve_local_mean", True) and darken == 1.0:
            # 抵消低光暗区噪声截断带来的均值抬升，确保退化仅擦除高频边缘而不改变亮度均值。
            denom = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            orig_mean = (img_01 * mask).sum(dim=(-2, -1), keepdim=True) / denom
            deg_mean = (degraded * mask).sum(dim=(-2, -1), keepdim=True) / denom
            degraded = (degraded + (orig_mean - deg_mean)).clamp(0.0, 1.0)

        mixed_01 = (img_01 * (1.0 - mask) + degraded * mask).clamp(0.0, 1.0)
        out[idx : idx + 1] = mixed_01 * 2.0 - 1.0
        applied[idx] = True

    return out.to(dtype=orig_dtype), applied
