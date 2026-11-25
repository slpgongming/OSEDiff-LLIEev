"""CPU regression tests for the real regularizer methods, without SD weights.

Extract the class as existing CPU tests do, avoiding optional diffusion imports.
The adapter-aware UNet fixture exercises activation, gradients and checkpoint IO;
it does not validate Stable Diffusion numerical quality.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from models.event_film_lora import EventLoRAConfig
from models.event_lora_utils import (
    clear_event_feats_for_all_event_lora, copy_compatible_state_dict,
    event_lora_state_keys, get_parent_module, iter_event_lora_modules,
    migrate_event_lora_state, remap_legacy_event_film_state_dict,
    replace_self_attn_projections_with_event_lora,
    set_event_feats_for_all_event_lora, set_event_lora_trainable,
    set_modulation_enabled_for_all_event_lora,
)
from test_event_lora_targets import FakePEFTLinear, FakeUNet


def regularizer_class():
    path = Path(__file__).resolve().parents[1] / "osediff_event_film.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"OSEDiffEventFiLMReg", "_load_compatible_named_parameters",
             "_assert_event_checkpoint_keys", "_validate_event_lora_config",
             "_keep_event_features_for_checkpoint_backward"}
    namespace = dict(globals())
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["OSEDiffEventFiLMReg"]


Regularizer = regularizer_class()


class ActivePEFTLinear(FakePEFTLinear):
    def forward(self, value):
        base = self.base_layer(value)
        if self.adapter not in self.active or not self.enabled:
            return base
        return base + self.lora_B[self.adapter](self.lora_A[self.adapter](value)) * self.scaling[self.adapter]


class ScoreUNet(FakeUNet):
    def __init__(self):
        super().__init__()
        for name, module in list(self.named_modules()):
            if isinstance(module, FakePEFTLinear):
                layer = ActivePEFTLinear(module.adapter)
                layer.load_state_dict(module.state_dict())
                layer.active, layer.enabled = ["default_others"], False
                parent, child = get_parent_module(self, name)
                setattr(parent, child, layer)

    def set_adapter(self, adapters):
        for module in self.modules():
            if isinstance(module, ActivePEFTLinear):
                module.active = list(adapters)

    def enable_adapters(self):
        for module in self.modules():
            if isinstance(module, ActivePEFTLinear):
                module.enabled = True

    def active_adapters(self):
        return next(module.active for module in self.modules()
                    if isinstance(module, ActivePEFTLinear))

    def forward(self, value, timestep=None, encoder_hidden_states=None):
        batch, channels, height, width = value.shape
        value = value.flatten(2).transpose(1, 2)
        for block in (*self.down_blocks, self.mid_block, *self.up_blocks):
            value = block.attn2(block.attn1(value))
        return SimpleNamespace(sample=value.transpose(1, 2).reshape(batch, channels, height, width))


class EventEncoder(nn.Module):
    out_channels_by_size = {"2": 3}

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 3, 1)

    def forward(self, events):
        return {"2": self.projection(events)}


def build_regularizer(targets=("v",), stage=2, variant="film_affine"):
    reg = Regularizer.__new__(Regularizer)
    nn.Module.__init__(reg)
    reg.args = SimpleNamespace(stage=stage, unet_lora_active_parts=(), unet_lora_trainable_parts=())
    reg.unet_update = ScoreUNet()
    reg.unet_fix = ScoreUNet().requires_grad_(False)
    reg._shared_event_encoder_ref = [None]
    reg.event_lora_config = None
    reg.event_film_installed = False
    reg.event_film_replaced_names = []
    reg.weight_dtype = torch.float32
    reg.noise_scheduler = SimpleNamespace(
        add_noise=lambda latent, noise, step: .8 * latent + .6 * noise,
        alphas_cumprod=torch.full((10,), .64),
    )
    encoder = EventEncoder()
    config = EventLoRAConfig(targets=targets, variant=variant, rank=2, alpha=4,
                            mod_channels=4, mod_num_heads=2)
    reg.set_shared_event_encoder(encoder, config)
    return reg, encoder


class RegularizerPolicyTests(unittest.TestCase):
    def test_all_adapters_and_event_weights_update_without_generator_gradients(self):
        for stage in (2, 3):
            with self.subTest(stage=stage):
                torch.manual_seed(13)
                reg, encoder = build_regularizer(stage=stage)
                reg.set_train()
                expected = set(reg.ORDINARY_LORA_ADAPTERS)
                self.assertEqual(set(reg.unet_update.active_adapters()), expected)
                self.assertTrue(all(m.enabled for m in reg.unet_update.modules()
                                    if isinstance(m, ActivePEFTLinear)))
                own_ids = {id(p) for p in reg.parameters()}
                self.assertTrue(own_ids.isdisjoint(id(p) for p in encoder.parameters()))
                frozen = {n: p.detach().clone() for n, p in reg.named_parameters() if not p.requires_grad}
                adapted = {n: p.detach().clone() for n, p in reg.named_parameters() if p.requires_grad}
                optimizer = torch.optim.AdamW([p for p in reg.parameters() if p.requires_grad], lr=.01)
                latent = torch.randn(2, 4, 2, 2, requires_grad=True)
                events = torch.randn(2, 3, 2, 2, requires_grad=True)
                reg.diff_loss(latent, torch.randn(2, 1, 4), torch.tensor([4]), events).backward()
                self.assertIsNone(latent.grad)
                self.assertIsNone(events.grad)
                self.assertTrue(all(p.grad is None for p in encoder.parameters()))
                for block in ("down_blocks.0", "mid_block", "up_blocks.0"):
                    ordinary = reg.unet_update.get_submodule(block + ".attn1.to_q")
                    self.assertGreater(ordinary.lora_B[ordinary.adapter].weight.grad.abs().sum().item(), 0)
                for _, module in iter_event_lora_modules(reg.unet_update):
                    self.assertTrue(module.lora_down.weight.requires_grad)
                    self.assertTrue(module.lora_up.weight.requires_grad)
                    self.assertIsNotNone(module.lora_up.weight.grad)
                    self.assertTrue(all(p.requires_grad for p in module.modulator.parameters()))
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in module.modulator.parameters()))
                    self.assertFalse(any(p.requires_grad for p in module.base_linear.parameters()))
                    self.assertIsNone(module.event_feats)
                optimizer.step()
                actual = dict(reg.named_parameters())
                for name, value in frozen.items():
                    self.assertTrue(torch.equal(actual[name], value), name)
                self.assertTrue(any(not torch.equal(actual[n], v) for n, v in adapted.items()))
                reg.zero_grad(set_to_none=True)
                vsd = reg.distribution_matching_loss(latent, torch.randn(2, 1, 4),
                    torch.randn(2, 1, 4), torch.tensor([4]), 7.5, events)
                vsd.backward()
                self.assertIsNotNone(latent.grad)
                self.assertTrue(all(p.grad is None for p in reg.parameters()))
                self.assertTrue(all(p.grad is None for p in encoder.parameters()))

    def test_checkpoint_round_trip_and_matching_legacy_policy(self):
        for variant in ("film_affine", "residual_cross_attn"):
            source, _ = build_regularizer(variant=variant)
            source.set_train()
            checkpoint = copy.deepcopy(source.checkpoint_state())
            self.assertNotIn("regularizer_lora_mode", checkpoint)
            restored, _ = build_regularizer(variant=variant)
            restored.load_ckpt(checkpoint)
            restored.set_train()
            for key, value in checkpoint["state_dict_reg"].items():
                torch.testing.assert_close(restored.state_dict_reg()[key], value)
            checkpoint.pop("regularizer_training_policy")
            checkpoint["regularizer_lora_mode"] = "event_film"
            restored.load_ckpt(checkpoint)

    def test_changed_or_unrecorded_policy_requires_weights_only_init(self):
        reg, _ = build_regularizer()
        reg.set_train()
        checkpoint = copy.deepcopy(reg.checkpoint_state())
        for changes in (
            {"regularizer_ordinary_lora_active_adapters": ("default_others",)},
            {"regularizer_ordinary_lora_trainable_adapters": ()},
            {"regularizer_lora_mode": "original"},
            {"regularizer_training_policy": "unknown"},
        ):
            invalid = {**checkpoint, **changes}
            with self.assertRaisesRegex(ValueError, "init_from_event_checkpoint"):
                reg.load_ckpt(invalid)
        with self.assertRaisesRegex(ValueError, "weights-only"):
            reg.load_ckpt({"state_dict_reg": checkpoint["state_dict_reg"]})
        reg.load_ckpt({"state_dict_reg": checkpoint["state_dict_reg"]}, strict_config=False)

    def test_original_peft_checkpoint_migrates_to_independent_event_ab(self):
        source = ScoreUNet()
        state = {n: p.detach().clone() for n, p in source.named_parameters() if "lora_" in n}
        reg, _ = build_regularizer()
        reg.load_ckpt({"regularizer_lora_mode": "original", "state_dict_reg": state}, strict_config=False)
        reg.set_train()
        for name, module in iter_event_lora_modules(reg.unet_update):
            adapter = ("default_encoder" if name.startswith("down") else
                       "default_decoder" if name.startswith("up") else "default_others")
            expected = state[f"{name}.lora_A.{adapter}.weight"]
            torch.testing.assert_close(module.lora_down.weight, expected)
            self.assertNotEqual(module.lora_down.weight.data_ptr(), expected.data_ptr())

    def test_no_event_targets_still_train_all_ordinary_adapters(self):
        reg, _ = build_regularizer(targets=())
        reg.set_train()
        self.assertEqual(list(iter_event_lora_modules(reg.unet_update)), [])
        reg.diff_loss(torch.randn(2, 4, 2, 2), torch.randn(2, 1, 4), torch.tensor([4]), None).backward()
        self.assertTrue(any(p.grad is not None for p in reg.unet_update.parameters()))
        checkpoint = reg.checkpoint_state()
        reg.load_ckpt(checkpoint)

    def test_event_target_migration_preserves_existing_v_weights(self):
        reg, _ = build_regularizer()
        reg.set_train()
        checkpoint = copy.deepcopy(reg.checkpoint_state())
        restored, _ = build_regularizer(targets=("q", "v"))
        restored.load_ckpt(checkpoint, strict_config=False, migrate_targets=True)
        restored.set_train()
        for key, value in checkpoint["state_dict_reg"].items():
            if ".attn1.to_v." in key:
                torch.testing.assert_close(restored.state_dict_reg()[key], value)


if __name__ == "__main__":
    unittest.main()
