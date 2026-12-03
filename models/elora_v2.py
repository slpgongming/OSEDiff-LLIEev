"""ELoRA v2: 解耦事件子空间 + 零锚点掩码局部交叉注意力 + 单点零初始化。

核心特性：
1. 与 PEFT 普通 RGB LoRA 彻底解耦：直接包裹原层，保留完整 Stage 1 普通 LoRA 激活。
2. 独立事件低秩空间 (A_ev, B_ev)，默认 rank=16 + rsLoRA 缩放（无 0.1 衰减），
   仅对 B_ev 零初始化，确保 Step 0 严格等价 Stage 1、Step 0 反向即获 O(1) 梯度。
3. 逐层私有轻量交叉注意力头，消除跨层 4D 坐标基冲突。
4. 零锚点令牌 (k_0, v_0=0) + 稀疏事件掩码 + 邻域活跃门控，数学保证 E=0 => delta=0 且静态区零泄漏。
5. 显式使用 2D 空间尺寸 (H, W) 与 stride 键，原生支持非方形与任意分辨率推理。
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.event_encoder_v2 import PixelRMSNorm, parse_elora_strides


ELORA_V2_TARGET_SUFFIXES = {
    "proj_in": "proj_in",
    "proj_out": "proj_out",
    "q": "attn1.to_q",
    "k": "attn1.to_k",
    "v": "attn1.to_v",
    "out": "attn1.to_out.0",
}
ELORA_V2_DEFAULT_TARGETS = ("proj_in", "proj_out")
ELORA_V2_ATTN_COMPARE_TARGETS = ("q", "v", "out")
ELORA_V2_ALLOWED_SCOPES = ("all", "decoder", "encoder")


def normalize_elora_v2_block_scope(value):
    scope = str(value or "all").strip().lower()
    if scope not in ELORA_V2_ALLOWED_SCOPES:
        raise ValueError(
            f"Invalid ELoRA v2 block_scope {value!r}; choose from {ELORA_V2_ALLOWED_SCOPES}."
        )
    return scope


def parse_elora_v2_targets(value, allow_auto=False):
    """解析 ELoRA v2 目标投影，支持 proj_in,proj_out,q,k,v,out 及别名。"""
    if not isinstance(value, str) and not value:
        return ()
    if isinstance(value, str):
        parts = [p.strip().lower() for p in value.split(",")]
    else:
        parts = [str(p).strip().lower() for p in value]
    if len(parts) == 1 and parts[0] == "auto" and allow_auto:
        return "auto"
    if len(parts) == 1 and parts[0] == "none":
        return ()
    if len(parts) == 1 and parts[0] in {"proj", "transformer_proj"}:
        return ELORA_V2_DEFAULT_TARGETS
    if len(parts) == 1 and parts[0] == "attn_compare":
        return ELORA_V2_ATTN_COMPARE_TARGETS
    if len(parts) == 1 and parts[0] == "all":
        return tuple(ELORA_V2_TARGET_SUFFIXES.keys())
    allowed = tuple(ELORA_V2_TARGET_SUFFIXES.keys())
    if not parts or any(p not in ELORA_V2_TARGET_SUFFIXES for p in parts) or len(parts) != len(set(parts)):
        raise ValueError(
            f"Invalid ELoRA v2 targets {value!r}; use none, auto, proj, attn_compare, all, "
            f"or a unique subset of {','.join(allowed)}."
        )
    return tuple(t for t in allowed if t in parts)


@dataclass(frozen=True)
class ELoRAV2Config:
    """ELoRA v2 完整结构配置。"""

    variant: str = "elora_v2"
    targets: tuple = ELORA_V2_DEFAULT_TARGETS
    strides: tuple = ("s8", "s16")
    rank: int = 16
    alpha: float = 4.0  # rsLoRA: scaling = alpha / sqrt(rank) -> 4/4 = 1.0
    mod_channels: int = 32
    mod_num_heads: int = 4
    mod_window_size: int = 8
    use_dwconv_pe: bool = True
    event_channels: int = 10
    activity_tau: float = 0.5
    activity_deadzone: float = 0.5
    zero_mean_delta: bool = True
    block_scope: str = "decoder"

    def __post_init__(self):
        object.__setattr__(self, "targets", parse_elora_v2_targets(self.targets))
        object.__setattr__(self, "strides", parse_elora_strides(self.strides))
        object.__setattr__(self, "zero_mean_delta", bool(self.zero_mean_delta))
        object.__setattr__(self, "block_scope", normalize_elora_v2_block_scope(self.block_scope))
        if self.variant != "elora_v2":
            raise ValueError(f"Expected variant='elora_v2', got {self.variant!r}.")
        if self.rank <= 0 or self.mod_channels <= 0:
            raise ValueError("rank and mod_channels must be positive.")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive.")
        if self.mod_num_heads <= 0 or self.mod_channels % self.mod_num_heads != 0:
            raise ValueError("mod_channels must be divisible by mod_num_heads.")
        if self.mod_window_size <= 0:
            raise ValueError("mod_window_size must be positive.")
        if self.event_channels <= 0 or self.activity_tau <= 0:
            raise ValueError("event_channels and activity_tau must be positive.")
        if self.activity_deadzone < 0:
            raise ValueError("activity_deadzone must be non-negative.")

    @property
    def scaling(self):
        return float(self.alpha) / math.sqrt(max(int(self.rank), 1))

    def to_dict(self):
        return asdict(self)


class ZeroAnchoredWindowCrossAttention(nn.Module):
    """
    带零值空令牌 (k_0, v_0=0) 的稀疏掩码局部窗口交叉注意力。

    - 支持任意非方形 (H, W) 特征图；
    - 仅对 active = (a_s > 0) & valid_pad 的事件 token 分配有限 logit，
      避免空像素稀释 softmax，并消除 padding 边界伪影；
    - 当窗口内无事件或事件与 RGB 语境冲突时，softmax 可将权重路由至零锚点令牌，
      保证全零事件输出严格为 0 且无 NaN。
    """

    def __init__(
        self,
        query_channels,
        event_channels,
        dim=32,
        num_heads=4,
        window_size=8,
        use_dwconv_pe=True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.query_channels = int(query_channels)
        self.event_channels = int(event_channels)
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.window_size = int(window_size)
        self.use_dwconv_pe = bool(use_dwconv_pe)

        self.z_proj = nn.Conv2d(self.query_channels, self.dim, kernel_size=1, bias=False)
        self.event_proj = nn.Conv2d(self.event_channels, self.dim, kernel_size=1, bias=False)
        if self.use_dwconv_pe:
            self.z_pos = nn.Conv2d(self.dim, self.dim, 3, padding=1, groups=self.dim, bias=False)
            self.event_pos = nn.Conv2d(self.dim, self.dim, 3, padding=1, groups=self.dim, bias=False)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.attn_out = nn.Linear(self.dim, self.dim, bias=False)

        # 零锚点令牌 (k_0, b_0)，其对应 value 恒为 0。
        self.null_key = nn.Parameter(torch.empty(1, self.num_heads, 1, self.head_dim))
        nn.init.normal_(self.null_key, std=0.02)
        self.null_bias = nn.Parameter(torch.zeros(1, self.num_heads, 1, 1))

    @staticmethod
    def _partition(x, win_h, win_w):
        bsz, channels, height, width = x.shape
        x = x.reshape(bsz, channels, height // win_h, win_h, width // win_w, win_w)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        return x.reshape(-1, win_h * win_w, channels)

    @staticmethod
    def _reverse(windows, win_h, win_w, bsz, height, width):
        channels = windows.shape[-1]
        x = windows.reshape(bsz, height // win_h, width // win_w, win_h, win_w, channels)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(bsz, channels, height, width)

    def forward(self, query_map, event_feat, event_activity):
        bsz, _, height, width = query_map.shape
        if event_feat.shape[-2:] != (height, width):
            event_feat = F.interpolate(
                event_feat, size=(height, width), mode="bilinear", align_corners=False
            )
        if event_activity.shape[-2:] != (height, width):
            event_activity = F.adaptive_max_pool2d(event_activity.float(), output_size=(height, width))

        event_feat = event_feat.to(device=query_map.device, dtype=query_map.dtype)
        event_activity = event_activity.to(device=query_map.device, dtype=torch.float32)

        win_h = min(self.window_size, height)
        win_w = min(self.window_size, width)
        pad_h = (win_h - height % win_h) % win_h
        pad_w = (win_w - width % win_w) % win_w
        padded_h = height + pad_h
        padded_w = width + pad_w

        query_pad = F.pad(query_map, (0, pad_w, 0, pad_h))
        event_pad = F.pad(event_feat, (0, pad_w, 0, pad_h))
        act_pad = F.pad(event_activity, (0, pad_w, 0, pad_h))
        valid_mask = torch.ones((bsz, 1, height, width), device=query_map.device, dtype=torch.bool)
        if pad_h > 0 or pad_w > 0:
            valid_mask = F.pad(valid_mask, (0, pad_w, 0, pad_h), value=False)

        q_feat = self.z_proj(query_pad)
        e_feat = self.event_proj(event_pad)
        if self.use_dwconv_pe:
            q_feat = q_feat + self.z_pos(q_feat)
            e_feat = e_feat + self.event_pos(e_feat)

        q_tokens = self._partition(q_feat, win_h, win_w)
        e_tokens = self._partition(e_feat, win_h, win_w)
        act_tokens = self._partition(act_pad, win_h, win_w)            # [NW, T, 1]
        valid_tokens = self._partition(valid_mask.to(dtype=torch.uint8), win_h, win_w) > 0

        query = self.q_proj(q_tokens)
        key = self.k_proj(e_tokens)
        value = self.v_proj(e_tokens)

        num_win, token_count, dim = query.shape
        query = query.reshape(num_win, token_count, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.reshape(num_win, token_count, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.reshape(num_win, token_count, self.num_heads, self.head_dim).transpose(1, 2)

        # [NW, 1, 1, T]
        act_key = act_tokens.squeeze(-1).unsqueeze(1).unsqueeze(2)
        active_key = (act_key > 0) & valid_tokens.squeeze(-1).unsqueeze(1).unsqueeze(2)

        with torch.autocast(device_type=query.device.type, enabled=False):
            q_f = query.float()
            k_f = key.float()
            v_f = value.float()
            scale = self.head_dim ** -0.5

            logits_ev = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
            logits_ev = logits_ev + torch.log(act_key.float().clamp_min(1e-6))
            logits_ev = logits_ev.masked_fill(~active_key, float("-inf"))

            logits_null = (
                torch.matmul(q_f, self.null_key.float().transpose(-2, -1)) * scale
                + self.null_bias.float()
            )
            logits = torch.cat([logits_ev, logits_null], dim=-1)
            attn = logits.softmax(dim=-1)
            attn_ev = attn[..., :-1]
            null_weight = attn[..., -1:].mean(dim=1)  # [NW, T, 1]
            attended = torch.matmul(attn_ev, v_f)

        attended = attended.to(dtype=value.dtype)
        attended = attended.transpose(1, 2).reshape(num_win, token_count, dim)
        attended = self.attn_out(attended)
        attended_map = self._reverse(attended, win_h, win_w, bsz, padded_h, padded_w)
        null_map = self._reverse(null_weight, win_h, win_w, bsz, padded_h, padded_w)
        return attended_map[:, :, :height, :width], null_map[:, :, :height, :width]


class DecoupledEventLoRABranch(nn.Module):
    """独立低秩事件分支：单点零初始化于 lora_up_ev，邻域物理门控保证零泄漏。"""

    def __init__(self, in_features, out_features, event_channels, config):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(config.rank)
        self.lora_alpha = float(config.alpha)
        self.scaling = float(config.scaling)
        self.zero_mean_delta = bool(getattr(config, "zero_mean_delta", True))

        self.lora_down_ev = nn.Linear(self.in_features, self.rank, bias=False)
        self.q_norm = PixelRMSNorm(self.rank)
        self.cross_attn = ZeroAnchoredWindowCrossAttention(
            query_channels=self.rank,
            event_channels=event_channels,
            dim=config.mod_channels,
            num_heads=config.mod_num_heads,
            window_size=config.mod_window_size,
            use_dwconv_pe=config.use_dwconv_pe,
        )
        self.out_reduce = nn.Conv2d(config.mod_channels, self.rank, kernel_size=1, bias=False)
        self.gate_net = nn.Conv2d(2 * self.rank, 1, kernel_size=1, bias=True)
        self.lora_up_ev = nn.Linear(self.rank, self.out_features, bias=False)

        # 标准 Kaiming 初始化下支，仅对最终升维矩阵 lora_up_ev 做单点零初始化。
        nn.init.kaiming_uniform_(self.lora_down_ev.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.out_reduce.weight, a=math.sqrt(5))
        nn.init.normal_(self.gate_net.weight, std=0.02)
        nn.init.zeros_(self.gate_net.bias)
        nn.init.zeros_(self.lora_up_ev.weight)

    def forward(self, hidden_states, event_context, spatial_hw, stride_key):
        is_4d = hidden_states.dim() == 4
        if is_4d:
            bsz, _, height, width = hidden_states.shape
            tokens = hidden_states.flatten(2).transpose(1, 2).contiguous()
        else:
            bsz, token_count, _ = hidden_states.shape
            height, width = spatial_hw
            if height * width != token_count:
                raise ValueError(
                    f"ELoRA v2 spatial_hw={(height, width)} does not match token_count={token_count}."
                )
            tokens = hidden_states

        u_tokens = self.lora_down_ev(tokens)
        u_map = u_tokens.transpose(1, 2).reshape(bsz, self.rank, height, width)
        u_map = self.q_norm(u_map)

        event_feat = event_context["features"][stride_key]
        event_act = event_context["activity"][stride_key]
        if event_act.shape[-2:] != (height, width):
            event_act = F.adaptive_max_pool2d(event_act.float(), output_size=(height, width))
        event_act = event_act.to(device=u_map.device, dtype=torch.float32)

        attended_map, null_map = self.cross_attn(u_map, event_feat, event_act)
        v_tilde = self.out_reduce(attended_map)

        # 直接使用经死区过滤后的物理密度包络，不再做 3x3 max_pool 膨胀导致静态区溢出。
        neigh_act = event_act
        gate_prob = torch.sigmoid(self.gate_net(torch.cat([u_map, v_tilde], dim=1)))
        gate = neigh_act.to(dtype=gate_prob.dtype) * gate_prob
        gated_map = gate * v_tilde
        if self.zero_mean_delta:
            # 活跃区零均值（高通）投影：禁止 ELoRA 输出全局 DC 亮度偏移，且无事件区严格保持 0。
            act_mask = (neigh_act > 0).to(dtype=gated_map.dtype)
            denom = act_mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
            spatial_mean = (gated_map * act_mask).sum(dim=(-2, -1), keepdim=True) / denom
            gated_map = (gated_map - spatial_mean) * act_mask

        gated_tokens = gated_map.flatten(2).transpose(1, 2).contiguous()
        delta_tokens = self.lora_up_ev(gated_tokens) * self.scaling
        if is_4d:
            delta = delta_tokens.transpose(1, 2).reshape(bsz, self.out_features, height, width)
        else:
            delta = delta_tokens
        return delta, {
            "gate": gate,
            "neigh_act": neigh_act,
            "null_weight": null_map,
            "v_tilde": v_tilde,
        }


class DecoupledEventLoRAWrapper(nn.Module):
    """
    包裹任意 Linear / 1x1 Conv2d（含 PEFT LoraLinear/LoraConv2d），
    完整保留原 RGB 路径，并在其上叠加独立解耦的 ELoRA v2 事件残差。
    """

    def __init__(self, wrapped_module, config, event_channels, stride_key, projection):
        super().__init__()
        in_features, out_features = self._infer_io_features(wrapped_module)
        self.wrapped = wrapped_module
        self.config = config
        self.stride_key = str(stride_key)
        self.projection = str(projection)
        self.rank = int(config.rank)
        self.lora_alpha = float(config.alpha)
        self.scaling = float(config.scaling)
        self.zero_mean_delta = bool(getattr(config, "zero_mean_delta", True))
        self.event_branch = DecoupledEventLoRABranch(
            in_features=in_features,
            out_features=out_features,
            event_channels=event_channels,
            config=config,
        )
        self.event_feats = None
        self.spatial_hw = None
        self.modulation_enabled = True
        self.last_gate = None
        self.last_delta = None
        self.last_debug = {}
        self.last_aux = {}
        self.last_visuals = {}

    @staticmethod
    def _infer_io_features(module):
        base = getattr(module, "base_layer", module)
        if isinstance(base, nn.Linear):
            return base.in_features, base.out_features
        if isinstance(base, nn.Conv2d) and tuple(base.kernel_size) == (1, 1):
            return base.in_channels, base.out_channels
        raise TypeError(
            f"DecoupledEventLoRAWrapper requires Linear or 1x1 Conv2d (or PEFT wrapper), got {type(base)}."
        )

    @property
    def variant(self):
        return self.config.variant

    def set_event_feats(self, event_feats):
        self.event_feats = event_feats

    def clear_event_feats(self):
        self.event_feats = None

    def set_spatial_hw(self, spatial_hw):
        self.spatial_hw = spatial_hw

    def clear_spatial_hw(self):
        self.spatial_hw = None

    def clear_regularization_cache(self):
        self.last_gate = None
        self.last_delta = None
        self.last_aux = {}

    def set_modulation_enabled(self, enabled):
        self.modulation_enabled = bool(enabled)

    def _resolve_spatial_hw(self, hidden_states):
        if hidden_states.dim() == 4:
            return int(hidden_states.shape[-2]), int(hidden_states.shape[-1])
        if self.spatial_hw is not None:
            return int(self.spatial_hw[0]), int(self.spatial_hw[1])
        token_count = int(hidden_states.shape[1])
        side = int(math.isqrt(token_count))
        if side * side == token_count:
            return side, side
        raise ValueError(
            f"ELoRA v2 requires spatial_hw for non-square token_count={token_count}; "
            "ensure Transformer2DModel spatial hooks are installed."
        )

    def forward(self, hidden_states):
        base_out = self.wrapped(hidden_states)
        if not self.modulation_enabled or self.event_feats is None or hidden_states.dim() not in (3, 4):
            self.last_gate = None
            self.last_delta = None
            self.last_aux = {}
            self.last_visuals = {}
            self.last_debug = {
                "base_norm": float(base_out.detach().float().norm().item()),
                "lora_norm": 0.0,
            }
            return base_out

        spatial_hw = self._resolve_spatial_hw(hidden_states)
        delta, aux = self.event_branch(hidden_states, self.event_feats, spatial_hw, self.stride_key)
        self.last_gate = aux["gate"]
        self.last_delta = delta
        self._record_debug(aux, base_out, delta, spatial_hw)
        return base_out + delta

    def _record_debug(self, aux, base_out, delta, spatial_hw):
        self.last_aux = {k: v.detach() for k, v in aux.items()}
        gate = aux["gate"].detach().float()
        neigh_act = aux["neigh_act"].detach().float()
        null_w = aux["null_weight"].detach().float()
        active_mask = neigh_act > 0
        inactive_mask = ~active_mask

        delta_f = delta.detach().float()
        if delta_f.dim() == 3:
            bsz, _, ch = delta_f.shape
            h, w = spatial_hw
            delta_map = delta_f.transpose(1, 2).reshape(bsz, ch, h, w)
        else:
            delta_map = delta_f
        delta_mag = delta_map.abs().mean(dim=1, keepdim=True)

        debug = {
            "base_norm": float(base_out.detach().float().norm().item()),
            "lora_norm": float(delta_f.norm().item()),
            "gate_mean": float(gate.mean().item()),
            "null_attn_mean": float(null_w.mean().item()),
            "delta_abs_mean": float(delta_mag.mean().item()),
        }
        if active_mask.any():
            debug["gate_active_mean"] = float(gate[active_mask].mean().item())
            debug["delta_active_abs_mean"] = float(delta_mag[active_mask].mean().item())
            debug["null_attn_active_mean"] = float(null_w[active_mask].mean().item())
        if inactive_mask.any():
            debug["gate_inactive_mean"] = float(gate[inactive_mask].mean().item())
            debug["delta_inactive_abs_mean"] = float(delta_mag[inactive_mask].mean().item())
        self.last_debug = debug
        self.last_visuals = {
            "gate": gate,
            "delta_abs": delta_mag,
            "null_weight": null_w,
        }
