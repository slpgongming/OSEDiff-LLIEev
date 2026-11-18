import math
import unittest

import torch

from dataloaders.sde_event_structure_dataset import refinement_polarity_voxel
from models.idea9_rgb_event_encoder import PolarityRGBEventEncoder


class Idea9Test(unittest.TestCase):
    def test_shard_clock_polarity_and_flip(self):
        # 首尾事件在裁剪外，中间同一像素的正负事件都必须留在第三箱。
        ticks = 10**15
        raw = torch.tensor([[ticks,0,0,1], [ticks+50,3,2,1],
                            [ticks+50,3,2,0], [ticks+100,0,0,1]])
        geometry = dict(scale=1, top=1, left=1, crop_h=4, crop_w=4, flip=True, image_size=4)
        view = refinement_polarity_voxel(raw, geometry)
        self.assertEqual(view.count_nonzero(), 2)
        self.assertAlmostEqual(view[2,1,1].item(), math.log(2))
        self.assertAlmostEqual(view[7,1,1].item(), math.log(2))
        self.assertEqual(refinement_polarity_voxel(raw[:0], geometry).count_nonzero(), 0)

    def test_empty_activity_and_reload(self):
        model = PolarityRGBEventEncoder().eval()
        rgb = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            empty = model(rgb, torch.zeros(1, 10, 32, 32))
            for base, fused in zip(empty.rgb_features, empty.fused_features):
                self.assertTrue(torch.equal(base, fused))
            voxel = torch.rand(1, 10, 32, 32)
            restored = PolarityRGBEventEncoder().eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            for a, b in zip(model(rgb, voxel).fused_features, restored(rgb, voxel).fused_features):
                self.assertTrue(torch.equal(a, b))
        model.train()
        model.rgb_encoder.eval().requires_grad_(False)
        sum(f.square().mean() for f in model(rgb, voxel).fused_features).backward()
        for module in (model.event_encoder, model.fusion):
            total = sum(p.grad.norm() for p in module.parameters() if p.grad is not None)
            self.assertTrue(torch.isfinite(total) and total > 0)
        self.assertTrue(all(p.grad is None for p in model.rgb_encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
