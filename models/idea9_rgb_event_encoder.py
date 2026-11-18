"""SDE 单帧编码器。RGB 提供底图，局部有事件的位置可以学习有符号修正。"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.rgb_event_encoder import (
    FEATURE_CHANNELS, EventPyramidEncoder, RGBEventEncoder, RGBEventEncoderConfig,
    RGBEventEncoderOutput, RGBPyramidEncoder, _safe_load_weights, sha256_file,
)


@dataclass(frozen=True)
class PolarityEncoderConfig(RGBEventEncoderConfig):
    event_channels: int = 10
    event_normalization: str = "full_shard_hard5_positive_then_negative_log1p_v1"
    variant: str = "idea9"


class LocalEventFusion(nn.Module):
    """每尺度利用两路特征、亮度和事件活动预测残差及一个共享空间门。"""
    def __init__(self, channels):
        super().__init__()
        width = min(channels, 32)
        self.features = nn.Sequential(
            nn.Conv2d(2 * channels + 2, width, 1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
        )
        self.delta = nn.Conv2d(width, channels, 1)
        self.gate = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.delta.weight, std=0.001)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.gate.bias)

    def forward(self, rgb, event, brightness, activity):
        size = rgb.shape[-2:]
        light = F.adaptive_avg_pool2d(brightness, size)
        mass = F.adaptive_max_pool2d(activity, size)
        available = F.max_pool2d(mass, 3, stride=1, padding=1) > 0
        context = self.features(torch.cat((rgb, event, light.to(rgb), mass.to(rgb)), dim=1))
        return rgb + available * self.gate(context).sigmoid() * self.delta(context)


class PolarityRGBEventEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PolarityEncoderConfig()
        self.rgb_encoder = RGBPyramidEncoder()
        self.event_encoder = EventPyramidEncoder(10)
        self.fusion = nn.ModuleList(LocalEventFusion(c) for c in FEATURE_CHANNELS)
        self.pretrained_manifest = None

    def load_pretrained(self, pretrained_root=None, encoder_i_path=None, encoder_e_path=None, **kwargs):
        paths = {}
        for name, path, module, filename in (
            ("encoder_i", encoder_i_path, self.rgb_encoder, "Encoder_I.pth"),
            ("encoder_e", encoder_e_path, self.event_encoder, "Encoder_E.pth"),
        ):
            source = Path(path) if path else Path(pretrained_root) / filename
            state = _safe_load_weights(source)
            if name == "encoder_e":
                # 两种极性独立更新，仅初始化时使用相反卷积核。
                key = "Conv1.conv.0.conv2d.weight"
                weight = state[key]
                state[key] = torch.cat((weight, -weight), dim=1)
            module.load_state_dict(state, strict=True)
            paths[name] = sha256_file(source)
        self.pretrained_manifest = {"sha256": paths, "event_init": "signed_pair"}

    def forward(self, rgb_minus1_1, events_refinement, fusion_mode="both"):
        if fusion_mode not in {"rgb", "event", "both"}:
            raise ValueError(f"Unknown fusion mode {fusion_mode}")
        rgb_input = RGBEventEncoder.adapt_rgb_input(rgb_minus1_1)
        rgb = self.rgb_encoder(rgb_input)
        events = self.event_encoder(events_refinement)
        brightness = rgb_input.mean(dim=1, keepdim=True)
        activity = events_refinement.sum(dim=1, keepdim=True)
        if fusion_mode == "rgb":
            fused = rgb
        else:
            if fusion_mode == "event":
                brightness = torch.zeros_like(brightness)
            fused = [block(r if fusion_mode == "both" else torch.zeros_like(r), e, brightness, activity)
                     for block, r, e in zip(self.fusion, rgb, events)]
        return RGBEventEncoderOutput(rgb, events, fused)
