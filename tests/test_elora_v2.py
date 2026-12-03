"""ELoRA v2 完整单元测试（纯 PyTorch CPU，不依赖外部权重或 diffusers/peft）。"""

import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataloaders.rgb_degradation import RGBDegradationConfig, apply_event_guided_rgb_degradation
from dataloaders.scene_split_utils import resolve_allowed_scenes
from models.elora_v2 import (
    DecoupledEventLoRAWrapper,
    ELoRAV2Config,
    ELORA_V2_ATTN_COMPARE_TARGETS,
    ELORA_V2_DEFAULT_TARGETS,
    parse_elora_v2_targets,
)
from models.elora_v2_utils import (
    get_elora_v2_param_groups,
    install_elora_v2,
    iter_elora_v2_modules,
    set_elora_v2_trainable,
)
from models.event_encoder_v2 import ZeroPreservingEventEncoder, parse_elora_strides
from models.event_lora_utils import (
    clear_event_feats_for_all_event_lora,
    collect_event_lora_debug,
    event_lora_state_keys,
    iter_event_lora_modules,
    set_event_feats_for_all_event_lora,
    set_event_lora_trainable,
    set_modulation_enabled_for_all_event_lora,
)
from models.event_losses import (
    active_normalized_event_loss,
    make_shuffled_or_noise_events,
    shuffled_gate_rejection_loss,
)


class MockPEFTLinear(nn.Module):
    """模拟已加载 Stage 1 普通 LoRA 的 PEFT Linear 层。"""

    def __init__(self, features, adapter, rank=4):
        super().__init__()
        self.base_layer = nn.Linear(features, features)
        self.lora_A = nn.ModuleDict({adapter: nn.Linear(features, rank, bias=False)})
        self.lora_B = nn.ModuleDict({adapter: nn.Linear(rank, features, bias=False)})
        self.scaling = {adapter: 2.0}
        self.adapter = adapter
        self.merged = False
        nn.init.normal_(self.lora_A[adapter].weight, std=0.1)
        nn.init.normal_(self.lora_B[adapter].weight, std=0.1)

    def forward(self, x):
        return self.base_layer(x) + self.lora_B[self.adapter](self.lora_A[self.adapter](x)) * self.scaling[self.adapter]


class MockSelfAttention(nn.Module):
    def __init__(self, dim, adapter):
        super().__init__()
        self.to_q = MockPEFTLinear(dim, adapter)
        self.to_k = MockPEFTLinear(dim, adapter)
        self.to_v = MockPEFTLinear(dim, adapter)
        self.to_out = nn.Sequential(MockPEFTLinear(dim, adapter), nn.Identity())

    def forward(self, x):
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        out = torch.matmul(attn.softmax(dim=-1), v)
        return self.to_out(out)


class MockTransformerBlock(nn.Module):
    def __init__(self, dim, adapter):
        super().__init__()
        self.attn1 = MockSelfAttention(dim, adapter)
        self.attn2 = MockSelfAttention(dim, adapter)

    def forward(self, x):
        return x + self.attn1(x)


class MockTransformer2DModel(nn.Module):
    """模拟 SD 2.1 Transformer2DModel（4D 输入 -> proj_in -> tokens -> block -> proj_out -> 4D）。"""

    def __init__(self, dim, adapter):
        super().__init__()
        self.proj_in = MockPEFTLinear(dim, adapter)
        self.transformer_blocks = nn.ModuleList([MockTransformerBlock(dim, adapter)])
        self.proj_out = MockPEFTLinear(dim, adapter)

    def forward(self, x):
        bsz, ch, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        tokens = self.proj_in(tokens)
        for block in self.transformer_blocks:
            tokens = block(tokens)
        tokens = self.proj_out(tokens)
        return x + tokens.transpose(1, 2).reshape(bsz, ch, height, width)


class MockStageBlock(nn.Module):
    def __init__(self, in_ch, out_ch, adapter, stride=1, has_attn=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.attentions = nn.ModuleList([MockTransformer2DModel(out_ch, adapter)]) if has_attn else nn.ModuleList()

    def forward(self, x):
        x = F.silu(self.conv(x))
        for attn in self.attentions:
            x = attn(x)
        return x


class MockSD21UNet(nn.Module):
    """包含 s8/s16/s32/s64 四个尺度的微型 UNet，模拟 SD 2.1 block 命名。"""

    def __init__(self, dim=16):
        super().__init__()
        self.down_blocks = nn.ModuleList([
            MockStageBlock(4, dim, "default_encoder", stride=1, has_attn=True),    # down_blocks.0 -> s8
            MockStageBlock(dim, dim, "default_encoder", stride=2, has_attn=True),  # down_blocks.1 -> s16
            MockStageBlock(dim, dim, "default_encoder", stride=2, has_attn=True),  # down_blocks.2 -> s32
            MockStageBlock(dim, dim, "default_encoder", stride=2, has_attn=False), # down_blocks.3 -> s64
        ])
        self.mid_block = MockStageBlock(dim, dim, "default_others", stride=1, has_attn=True)  # mid_block -> s64
        self.up_blocks = nn.ModuleList([
            MockStageBlock(dim, dim, "default_decoder", stride=1, has_attn=False), # up_blocks.0 -> s64
            MockStageBlock(dim, dim, "default_decoder", stride=1, has_attn=True),  # up_blocks.1 -> s32
            MockStageBlock(dim, dim, "default_decoder", stride=1, has_attn=True),  # up_blocks.2 -> s16
            MockStageBlock(dim, dim, "default_decoder", stride=1, has_attn=True),  # up_blocks.3 -> s8
        ])
        self.conv_out = nn.Conv2d(dim, 4, 3, padding=1)

    def forward(self, latent):
        h0 = self.down_blocks[0](latent)
        h1 = self.down_blocks[1](h0)
        h2 = self.down_blocks[2](h1)
        h3 = self.down_blocks[3](h2)
        h = self.mid_block(h3)
        h = self.up_blocks[0](h)
        h = F.interpolate(h, size=h2.shape[-2:], mode="nearest") + h2
        h = self.up_blocks[1](h)
        h = F.interpolate(h, size=h1.shape[-2:], mode="nearest") + h1
        h = self.up_blocks[2](h)
        h = F.interpolate(h, size=h0.shape[-2:], mode="nearest") + h0
        h = self.up_blocks[3](h)
        return self.conv_out(h)


class ELoRAV2Tests(unittest.TestCase):
    def test_parse_targets_and_strides(self):
        self.assertEqual(parse_elora_v2_targets("proj"), ELORA_V2_DEFAULT_TARGETS)
        self.assertEqual(parse_elora_v2_targets("attn_compare"), ELORA_V2_ATTN_COMPARE_TARGETS)
        self.assertEqual(parse_elora_v2_targets("out, q, v"), ("q", "v", "out"))
        self.assertEqual(parse_elora_v2_targets("proj_out,proj_in"), ("proj_in", "proj_out"))
        self.assertEqual(parse_elora_strides("16,8"), ("s8", "s16"))
        self.assertEqual(parse_elora_strides("s8,s16,s32"), ("s8", "s16", "s32"))
        with self.assertRaises(ValueError):
            parse_elora_strides("64")
        with self.assertRaises(ValueError):
            parse_elora_v2_targets("q,q")

    def test_zero_preserving_event_encoder_strict_zero_and_no_unused_layers(self):
        enc = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8", "s16"))
        self.assertIsNone(enc.down_s32)
        zeros = torch.zeros(2, 10, 64, 80)
        out = enc(zeros)
        self.assertEqual(set(out["features"].keys()), {"s8", "s16"})
        self.assertEqual(out["features"]["s8"].shape, (2, 64, 8, 10))
        self.assertEqual(out["features"]["s16"].shape, (2, 96, 4, 5))
        for key in ("s8", "s16"):
            self.assertEqual(out["features"][key].abs().max().item(), 0.0)
            self.assertEqual(out["activity"][key].abs().max().item(), 0.0)

        # 验证所有参数在 s8,s16 前向后均收到梯度（DDP 无 unused params）。
        ev = torch.rand(2, 10, 64, 80)
        out2 = enc(ev)
        loss = sum(f.square().mean() for f in out2["features"].values())
        loss.backward()
        for name, param in enc.named_parameters():
            self.assertIsNotNone(param.grad, f"Unused encoder parameter: {name}")

    def test_exact_zero_event_invariance_even_after_nonzero_weights(self):
        for targets in (ELORA_V2_DEFAULT_TARGETS, ELORA_V2_ATTN_COMPARE_TARGETS):
            with self.subTest(targets=targets):
                unet = MockSD21UNet(dim=16).eval()
                enc = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8", "s16")).eval()
                cfg = ELoRAV2Config(targets=targets, strides=("s8", "s16"), rank=8, alpha=4.0, mod_channels=16, mod_num_heads=4, mod_window_size=4, block_scope="all")
                latent = torch.randn(1, 4, 8, 10)  # 非方形 64x80 对应 latent 8x10
                rgb_baseline = unet(latent).detach()

                count, names = install_elora_v2(unet, cfg, enc.out_channels_by_stride)
                # down_blocks.0, down_blocks.1, up_blocks.2, up_blocks.3 共 4 个 block，不包含 s32 和 mid_block(s64)
                self.assertEqual(count, 4 * len(targets))
                self.assertTrue(all("mid_block" not in n and "down_blocks.2" not in n and "up_blocks.1" not in n for n in names))

                # 故意把零初始化的 lora_up_ev 改为随机大权重，验证 E=0 时依然严格为 0！
                for _, wrapper in iter_elora_v2_modules(unet):
                    nn.init.normal_(wrapper.event_branch.lora_up_ev.weight, std=0.5)

                zero_feats = enc(torch.zeros(1, 10, 64, 80))
                set_event_feats_for_all_event_lora(unet, zero_feats)
                try:
                    zero_out = unet(latent)
                finally:
                    clear_event_feats_for_all_event_lora(unet)
                torch.testing.assert_close(zero_out, rgb_baseline, rtol=0.0, atol=1e-6)

                # 输入非零空间变化事件时，输出应与 RGB 基线产生显著差异。
                real_ev = torch.zeros(1, 10, 64, 80)
                real_ev[:, :, 8:40, 8:48] = torch.rand(1, 10, 32, 40) * 3.0
                real_feats = enc(real_ev)
                set_event_feats_for_all_event_lora(unet, real_feats)
                try:
                    real_out = unet(latent)
                finally:
                    clear_event_feats_for_all_event_lora(unet)
                self.assertGreater((real_out - rgb_baseline).abs().max().item(), 1e-3)

    def test_spatial_locality_inactive_region_stays_strictly_zero(self):
        cfg = ELoRAV2Config(targets=("proj_in",), strides=("s8",), rank=8, alpha=4.0, mod_channels=16, mod_num_heads=4, mod_window_size=4)
        enc = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8",))
        base = MockPEFTLinear(16, "default_encoder")
        wrapper = DecoupledEventLoRAWrapper(base, cfg, event_channels=64, stride_key="s8", projection="proj_in")
        nn.init.normal_(wrapper.event_branch.lora_up_ev.weight, std=0.5)

        # 仅左上 16x16（latent 2x2）有强空间变化事件，右下区域远离事件。
        ev = torch.zeros(1, 10, 128, 128)
        ev[:, :, :16, :16] = torch.rand(1, 10, 16, 16) * 4.0 + 1.0
        ev_ctx = enc(ev)
        x = torch.randn(1, 16 * 16, 16)
        wrapper.set_spatial_hw((16, 16))
        wrapper.set_event_feats(ev_ctx)
        out_with_ev = wrapper(x)
        wrapper.clear_event_feats()
        out_rgb = wrapper(x)

        diff = (out_with_ev - out_rgb).transpose(1, 2).reshape(1, 16, 16, 16)
        self.assertGreater(diff[:, :, :2, :2].abs().max().item(), 1e-3)
        # 右下象限（[8:, 8:]）远离左上事件与 3x3 邻域，增量必须严格为 0。
        self.assertEqual(diff[:, :, 8:, 8:].abs().max().item(), 0.0)

    def test_nonsquare_resolutions_and_active_frozen_ordinary_lora_gradient_health(self):
        unet = MockSD21UNet(dim=16)
        enc = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8", "s16"))
        cfg = ELoRAV2Config(targets=("proj_in", "proj_out"), strides=("s8", "s16"), rank=8, alpha=4.0, mod_channels=16, mod_num_heads=4, mod_window_size=4)
        install_elora_v2(unet, cfg, enc.out_channels_by_stride)

        # 模拟 Stage 2A：全部普通 PEFT LoRA 保持激活但冻结，仅训练 ELoRA v2 + EventEncoderV2。
        unet.requires_grad_(False)
        enc.requires_grad_(True)
        set_event_lora_trainable(unet, train_lora=False, train_modulation=True)

        event_up, event_core = get_elora_v2_param_groups(unet, enc)
        self.assertGreater(len(event_up), 0)
        self.assertGreater(len(event_core), 0)
        opt = torch.optim.AdamW([
            {"params": event_up, "lr": 1e-2, "weight_decay": 0.0},
            {"params": event_core, "lr": 3e-3, "weight_decay": 1e-4},
        ])

        # 测试非方形 SDE 填充尺寸 384x320 的等比缩小版 (48x40 -> latent 6x5, 64x96 -> latent 8x12)
        for img_h, img_w in ((64, 80), (48, 64)):
            latent = torch.randn(2, 4, img_h // 8, img_w // 8)
            target = torch.randn_like(latent)
            ev = torch.zeros(2, 10, img_h, img_w)
            ev[:, :, 4:24, 4:24] = 2.0

            # Step 0: B_ev=0，反向必须给 event_up 提供显著非零梯度
            opt.zero_grad()
            feats = enc(ev)
            set_event_feats_for_all_event_lora(unet, feats)
            pred0 = unet(latent)
            loss0 = F.mse_loss(pred0, target)
            loss0.backward()
            clear_event_feats_for_all_event_lora(unet)

            self.assertTrue(all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in event_up))
            # 验证冻结的普通 PEFT LoRA 未收到梯度
            for name, p in unet.named_parameters():
                if "lora_A." in name or "lora_B." in name:
                    self.assertIsNone(p.grad, f"Frozen ordinary LoRA got grad: {name}")
            opt.step()

            # Step 1: B_ev 离开 0 后，event_core（含 EventEncoderV2、A_ev、cross_attn、null_key、gate）必须全部获非零梯度
            opt.zero_grad()
            feats = enc(ev)
            set_event_feats_for_all_event_lora(unet, feats)
            pred1 = unet(latent)
            loss1 = F.mse_loss(pred1, target)
            loss1.backward()
            clear_event_feats_for_all_event_lora(unet)

            nonzero_core = sum(1 for p in event_core if p.grad is not None and p.grad.abs().sum().item() > 0)
            self.assertEqual(nonzero_core, len(event_core), "Not all ELoRA v2 core/encoder params received grad on Step 1.")
            debug = collect_event_lora_debug(unet)
            self.assertIn("gate_active_mean", debug)
            self.assertIn("null_attn_mean", debug)

    def test_rgb_degradation_and_active_normalized_loss_and_shuffled_gate(self):
        gen = torch.Generator().manual_seed(42)
        x_src = torch.full((2, 3, 64, 64), -0.2)
        x_tgt = torch.full((2, 3, 64, 64), 0.4)
        events = torch.zeros(2, 10, 64, 64)
        events[0, 0, 10:20, 10:20] = 2.0
        events[1, 5, 40:50, 40:50] = 3.0

        cfg = RGBDegradationConfig(enabled=True, prob_start=1.0, prob_end=0.5)
        self.assertAlmostEqual(cfg.prob_at_step(0, 100), 1.0)
        self.assertAlmostEqual(cfg.prob_at_step(100, 100), 0.5)

        ev_in, shuf_mask = make_shuffled_or_noise_events(events, prob=1.0, generator=gen)
        self.assertTrue(bool(shuf_mask.all().item()))
        torch.testing.assert_close(ev_in[0], events[1])

        deg_x, applied = apply_event_guided_rgb_degradation(
            x_src, events, cfg, step=0, max_steps=100, skip_mask=torch.tensor([False, True]), generator=gen
        )
        self.assertTrue(bool(applied[0].item()))
        self.assertFalse(bool(applied[1].item()))
        torch.testing.assert_close(deg_x[1], x_src[1])
        self.assertGreater((deg_x[0] - x_src[0]).abs().max().item(), 1e-3)

        # 活跃区归一化损失在稀疏和全零事件上均有限且可反传。
        pred = x_src.clone().requires_grad_(True)
        loss_ev = active_normalized_event_loss(pred, x_tgt, events)
        self.assertTrue(torch.isfinite(loss_ev))
        self.assertGreater(loss_ev.item(), 0.0)
        loss_ev.backward()
        self.assertIsNotNone(pred.grad)

        loss_zero_ev = active_normalized_event_loss(pred.detach().requires_grad_(True), x_tgt, torch.zeros_like(events))
        self.assertEqual(loss_zero_ev.item(), 0.0)

        # 错位事件门控拒止损失可反传。
        unet = MockSD21UNet(dim=16)
        enc = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8", "s16"))
        v2_cfg = ELoRAV2Config(targets=("proj_in",), strides=("s8", "s16"), rank=8, alpha=4.0, mod_channels=16, mod_num_heads=4, mod_window_size=4)
        install_elora_v2(unet, v2_cfg, enc.out_channels_by_stride)
        set_event_feats_for_all_event_lora(unet, enc(events))
        _ = unet(torch.randn(2, 4, 8, 8))
        gate_loss = shuffled_gate_rejection_loss(unet, torch.tensor([True, False]))
        self.assertTrue(torch.isfinite(gate_loss))
        self.assertGreater(gate_loss.item(), 0.0)
        gate_loss.backward()
        clear_event_feats_for_all_event_lora(unet)

    def test_scene_split_filtering_and_state_keys_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            split_path = os.path.join(tmpdir, "split.json")
            with open(split_path, "w", encoding="utf-8") as f:
                json.dump({"train": ["i_0", "i_18"], "validation": ["i_6"]}, f)
            self.assertEqual(resolve_allowed_scenes(split_path, "train"), {"i_0", "i_18"})
            self.assertEqual(resolve_allowed_scenes(split_path, "validation"), {"i_6"})
            self.assertIsNone(resolve_allowed_scenes(split_path, "all"))
            self.assertIsNone(resolve_allowed_scenes(None, "train"))

        # 验证 ELoRA v2 权重键可完整过滤、保存并还原。
        unet1 = MockSD21UNet(dim=16).eval()
        unet2 = MockSD21UNet(dim=16).eval()
        unet2.load_state_dict(unet1.state_dict())
        enc = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8", "s16")).eval()
        cfg = ELoRAV2Config(targets=("proj_in", "proj_out"), strides=("s8", "s16"), rank=8, alpha=4.0, mod_channels=16, mod_num_heads=4, mod_window_size=4)
        install_elora_v2(unet1, cfg, enc.out_channels_by_stride)
        install_elora_v2(unet2, cfg, enc.out_channels_by_stride)
        for _, m in iter_elora_v2_modules(unet1):
            nn.init.normal_(m.event_branch.lora_up_ev.weight, std=0.2)

        markers = ("lora", "conv_in") + event_lora_state_keys()
        saved = {k: v.clone() for k, v in unet1.state_dict().items() if any(mk in k for mk in markers)}
        own = unet2.state_dict()
        for k, v in saved.items():
            own[k].copy_(v)

        ev = torch.rand(1, 10, 64, 80)
        latent = torch.randn(1, 4, 8, 10)
        feats = enc(ev)
        set_event_feats_for_all_event_lora(unet1, feats)
        set_event_feats_for_all_event_lora(unet2, feats)
        try:
            out1 = unet1(latent)
            out2 = unet2(latent)
        finally:
            clear_event_feats_for_all_event_lora(unet1)
            clear_event_feats_for_all_event_lora(unet2)
        torch.testing.assert_close(out1, out2, rtol=0.0, atol=1e-6)

        # 验证关闭 modulation 时退化为纯 RGB
        set_modulation_enabled_for_all_event_lora(unet1, False)
        set_event_feats_for_all_event_lora(unet1, feats)
        out_mod_off = unet1(latent)
        clear_event_feats_for_all_event_lora(unet1)
        set_modulation_enabled_for_all_event_lora(unet1, True)
        set_event_feats_for_all_event_lora(unet1, enc(torch.zeros_like(ev)))
        out_zero_ev = unet1(latent)
        clear_event_feats_for_all_event_lora(unet1)
        torch.testing.assert_close(out_mod_off, out_zero_ev, rtol=0.0, atol=1e-6)


        # 验证 v2.1 新特性：暗电流死区过滤 + 活跃区零均值残差 + legacy remap 不误改 event_branch 键。
        from models.event_lora_utils import remap_legacy_event_film_state_dict

        enc_dz = ZeroPreservingEventEncoder(
            in_channels=10, base_channels=16, strides=("s8",), activity_tau=0.5, activity_deadzone=0.5
        )
        # 弱暗电流底噪（平均密度 0.1 < deadzone=0.5）应被严格过滤为 0。
        weak_noise = torch.full((1, 10, 64, 64), 0.01)
        weak_out = enc_dz(weak_noise)
        self.assertEqual(weak_out["activity"]["s8"].abs().max().item(), 0.0)
        self.assertEqual(weak_out["features"]["s8"].abs().max().item(), 0.0)

        # 活跃区零均值约束验证：非零 delta 的通道内空间均值应严格为 0。
        cfg_zm = ELoRAV2Config(
            targets=("proj_in",), strides=("s8",), rank=8, alpha=4.0,
            mod_channels=16, mod_num_heads=4, mod_window_size=4,
            activity_tau=0.5, activity_deadzone=0.5, zero_mean_delta=True,
        )
        wrapper_zm = DecoupledEventLoRAWrapper(
            MockPEFTLinear(16, "default_encoder"), cfg_zm, event_channels=64, stride_key="s8", projection="proj_in"
        )
        nn.init.normal_(wrapper_zm.event_branch.lora_up_ev.weight, std=0.5)
        strong_ev = torch.zeros(1, 10, 64, 64)
        strong_ev[:, :, :32, :32] = torch.rand(1, 10, 32, 32) * 3.0 + 0.5
        wrapper_zm.set_spatial_hw((8, 8))
        wrapper_zm.set_event_feats(enc_dz(strong_ev))
        x_in = torch.randn(1, 64, 16)
        _ = wrapper_zm(x_in)
        self.assertIsNotNone(wrapper_zm.last_delta)
        self.assertGreater(wrapper_zm.last_delta.abs().max().item(), 1e-3)
        self.assertLess(wrapper_zm.last_delta.mean(dim=1).abs().max().item(), 1e-5)

        # remap_legacy_event_film_state_dict 绝不能把 .event_branch.cross_attn.z_proj 误改成 .modulator.z_proj。
        v2_keys = {
            "down_blocks.0.attentions.0.proj_in.event_branch.cross_attn.z_proj.weight": torch.zeros(1),
            "down_blocks.0.attentions.0.proj_in.event_branch.cross_attn.event_proj.weight": torch.zeros(1),
        }
        remapped = remap_legacy_event_film_state_dict(v2_keys)
        self.assertEqual(set(remapped.keys()), set(v2_keys.keys()))

        # 验证 v2.2 新特性：decoder-only scope 仅包裹 up_blocks，以及低频亮度/静态区锚定损失可反传。
        from models.event_losses import low_freq_luma_loss, quiet_region_anchor_loss

        unet_dec = MockSD21UNet(dim=16)
        enc_dec = ZeroPreservingEventEncoder(in_channels=10, base_channels=16, strides=("s8", "s16"))
        cfg_dec = ELoRAV2Config(
            targets=("proj_in", "proj_out"), strides=("s8", "s16"),
            rank=8, alpha=4.0, mod_channels=16, mod_num_heads=4, mod_window_size=4,
            block_scope="decoder",
        )
        cnt_dec, names_dec = install_elora_v2(unet_dec, cfg_dec, enc_dec.out_channels_by_stride)
        self.assertEqual(cnt_dec, 4)  # 仅 up_blocks.2 和 up_blocks.3 各 2 层
        self.assertTrue(all(n.startswith("up_blocks.") for n in names_dec))

        pred_t = torch.randn(2, 3, 64, 64, requires_grad=True)
        gt_t = torch.randn(2, 3, 64, 64)
        ev_t = torch.zeros(2, 10, 64, 64)
        ev_t[:, :, :16, :16] = 2.0
        l_total = low_freq_luma_loss(pred_t, gt_t) + quiet_region_anchor_loss(pred_t, gt_t, ev_t, deadzone=0.5)
        l_total.backward()
        self.assertIsNotNone(pred_t.grad)
        self.assertGreater(pred_t.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
