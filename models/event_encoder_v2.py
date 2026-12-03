"""零保真多尺度事件编码器（ELoRA v2）。

设计目标：
1. 严格零输入不变性：无偏置卷积 + 逐像素通道 RMSNorm + SiLU，保证 E=0 => e_s=0。
2. 抗稀疏度波动：RMSNorm 仅沿通道维归一化，不做空间均值/方差统计，
   避免 GroupNorm 在 95%+ 零像素区域注入巨大偏置或放大噪点。
3. 相对下采样倍率索引：按 stride 键 ("s8", "s16", "s32") 输出特征与物理活跃度包络，
   原生支持任意长宽比与分辨率，且仅构建实际使用到的最大 stride 以避免 DDP 未使用参数。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


ELORA_V2_ALLOWED_STRIDES = ("s8", "s16", "s32")
_STRIDE_INT_MAP = {"8": "s8", "s8": "s8", "16": "s16", "s16": "s16", "32": "s32", "s32": "s32"}


def parse_elora_strides(value):
    """将 stride 配置规范化为有序元组，例如 '8,16' -> ('s8', 's16')。"""
    if isinstance(value, str):
        parts = [p.strip().lower() for p in value.split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in value]
    if not parts:
        raise ValueError("elora_strides cannot be empty; choose a subset of 8,16,32.")
    normalized = []
    for part in parts:
        if part not in _STRIDE_INT_MAP:
            raise ValueError(
                f"Invalid ELoRA v2 stride {part!r}; supported values are 8, 16, 32 (or s8, s16, s32)."
            )
        key = _STRIDE_INT_MAP[part]
        if key in normalized:
            raise ValueError(f"Duplicate ELoRA v2 stride: {value!r}")
        normalized.append(key)
    return tuple(s for s in ELORA_V2_ALLOWED_STRIDES if s in normalized)


class PixelRMSNorm(nn.Module):
    """逐像素通道 RMSNorm（无 shift 偏置）：严格满足 RMSNorm(0) == 0。"""

    def __init__(self, channels, eps=1e-2):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.channels, 1, 1))

    def forward(self, x):
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=1, keepdim=True) + self.eps)
        out = (x_f / rms) * self.weight.float()
        return out.to(dtype=orig_dtype)


class ZeroPreservingConvBlock(nn.Module):
    """无偏置残差卷积块：所有层均满足 f(0) == 0。"""

    def __init__(self, in_channels, out_channels, stride=1, eps=1e-2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = PixelRMSNorm(out_channels, eps=eps)
        self.act1 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = PixelRMSNorm(out_channels, eps=eps)
        self.act2 = nn.SiLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act2(h + residual)


class ZeroPreservingEventEncoder(nn.Module):
    """
    零保真多尺度事件编码器，输出相对 stride 特征字典及物理活跃度包络。

    输入：
        events: [B, C_event, H, W]（默认 C_event=10，对应正负极性分离 log1p 体素）
    输出：
        {
            "features": {"s8": [B, 64, H/8, W/8], ...},
            "activity": {"s8": [B, 1, H/8, W/8], ...},  # [0, 1]，无事件处严格为 0
        }
    """

    def __init__(
        self,
        in_channels=10,
        base_channels=32,
        strides=("s8", "s16"),
        activity_tau=0.5,
        activity_deadzone=0.5,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.strides = parse_elora_strides(strides)
        self.activity_tau = float(activity_tau)
        self.activity_deadzone = float(activity_deadzone)
        if self.activity_tau <= 0:
            raise ValueError(f"activity_tau must be positive, got {activity_tau}.")
        if self.activity_deadzone < 0:
            raise ValueError(f"activity_deadzone must be non-negative, got {activity_deadzone}.")

        max_stride = max(int(s[1:]) for s in self.strides)
        self.stem = ZeroPreservingConvBlock(self.in_channels, self.base_channels, stride=2)
        self.down_s4 = ZeroPreservingConvBlock(self.base_channels, 64, stride=2)
        self.down_s8 = ZeroPreservingConvBlock(64, 64, stride=2)
        self.down_s16 = ZeroPreservingConvBlock(64, 96, stride=2) if max_stride >= 16 else None
        self.down_s32 = ZeroPreservingConvBlock(96, 128, stride=2) if max_stride >= 32 else None

        all_channels = {"s8": 64, "s16": 96, "s32": 128}
        self.out_channels_by_stride = {s: all_channels[s] for s in self.strides}
        # 兼容依赖 out_channels_by_size 属性的调用方。
        self.out_channels_by_size = dict(self.out_channels_by_stride)

    def _compute_activity(self, raw_activity, target_hw):
        # 局部平均密度 + 暗电流死区阈值：过滤 SDE 全图稀疏暗电流底噪，仅保留真实密集边缘块。
        pooled = F.adaptive_avg_pool2d(raw_activity, output_size=target_hw)
        if self.activity_deadzone > 0.0:
            pooled = F.relu(pooled - self.activity_deadzone)
        return 1.0 - torch.exp(-pooled / self.activity_tau)

    def forward(self, events):
        raw_activity = events.float().abs().sum(dim=1, keepdim=True)
        x = self.stem(events)
        x = self.down_s4(x)
        feat_s8 = self.down_s8(x)

        all_feats = {"s8": feat_s8}
        if self.down_s16 is not None:
            feat_s16 = self.down_s16(feat_s8)
            all_feats["s16"] = feat_s16
            if self.down_s32 is not None:
                all_feats["s32"] = self.down_s32(feat_s16)

        features = {}
        activity = {}
        for stride_key in self.strides:
            feat = all_feats[stride_key]
            act = self._compute_activity(raw_activity, feat.shape[-2:])
            # 乘以密度包络：暗电流死区严格归零，强边缘保留连续幅值梯度。
            features[stride_key] = feat * act.to(dtype=feat.dtype)
            activity[stride_key] = act
        return {"features": features, "activity": activity}
