"""无 CUDA/模型权重依赖：验证真实选择器和激活方法的范围及可逆性。"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

source = ast.parse((Path(__file__).resolve().parents[1] / "osediff_event_film.py").read_text(encoding="utf-8"))
names = {"UNET_LORA_PARTS", "_UNET_LORA_ADAPTERS", "LIGHT_CONTRIBUTOR_PARTS", "_ordinary_lora_selected", "parse_unet_lora_parts", "validate_unet_lora_training_parts"}
nodes = [n for n in source.body if getattr(n, "name", None) in names or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
method = next(m for c in source.body if isinstance(c, ast.ClassDef) and c.name == "OSEDiffEventFiLMGen" for m in c.body if isinstance(m, ast.FunctionDef) and m.name == "activate_lora_adapters")
ns = {}
exec(compile(ast.Module(body=nodes+[method], type_ignores=[]), "osediff_event_film.py", "exec"), ns)

class LightContributorTests(unittest.TestCase):
    def test_selection_and_training_validation(self):
        parse = ns["parse_unet_lora_parts"]
        parts = parse("LightContributor")
        self.assertEqual(parts, ("up_blocks.3", "conv_out"))
        selected = ns["_ordinary_lora_selected"]
        for name, want in [("up_blocks.3.attentions.0", True), ("conv_out", True), ("up_blocks.2.attentions.0", False), ("up_blocks.30", False), ("conv_outside", False), ("down_blocks.0", False)]:
            self.assertEqual(selected(name, "default_decoder", parts), want)
        validate = ns["validate_unet_lora_training_parts"]
        validate("up", "LightContributor")
        validate("LightContributor", "conv_out")
        with self.assertRaises(ValueError): validate("LightContributor", "up")
        with self.assertRaises(ValueError): validate("none", "LightContributor")
        with self.assertRaises(ValueError): parse("unknown")

    def test_activation_restores_scales_and_leaves_base_and_event_untouched(self):
        modules = {name: SimpleNamespace(lora_A={"default_decoder": object()}, scaling={"default_decoder": 2.0}, base_weight=7) for name in ["up_blocks.2.proj", "up_blocks.3.proj", "conv_out"]}
        event = SimpleNamespace(event_weight=11)
        unet = SimpleNamespace(named_modules=lambda: list(modules.items())+[("event", event)], set_adapter=lambda x: None, enable_adapters=lambda: None, disable_adapters=lambda: None)
        model = SimpleNamespace(unet=unet, vae=SimpleNamespace(set_adapter=lambda x: None))
        activate = ns["activate_lora_adapters"]
        for choice, expected in [("LightContributor", [0,2,2]), ("none", [0,0,0]), ("up", [2,2,2]), ("conv_out", [0,0,2]), ("LightContributor", [0,2,2])]:
            activate(model, choice)
            self.assertEqual([m.scaling["default_decoder"] for m in modules.values()], expected)
            self.assertTrue(all(m.base_weight == 7 for m in modules.values()))
            self.assertEqual(event.event_weight, 11)

if __name__ == "__main__": unittest.main()
