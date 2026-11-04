"""CPU 回归：指标路由与预处理不依赖 PyIQA 网络权重或外部下载。"""

import sys
import types
import unittest
from unittest.mock import patch

import torch

from my_utils.quality_metrics import METRIC_NAMES, build_quality_metrics, compute_quality_metrics


class QualityMetricTests(unittest.TestCase):
    def test_both_channels_share_clamped_fp32_rgb_pair(self):
        calls = []
        seen = []

        class Metric(torch.nn.Module):
            def __init__(self, name, settings):
                super().__init__()
                self.name, self.settings = name, settings

            def forward(self, prediction, target):
                seen.append((prediction, target))
                self.assertions(prediction, target)
                # 让两类路由返回可区分值，捕捉 RGB 列复用 Y 值的回归。
                return torch.tensor(1.0 if self.settings.get("test_y_channel") else 2.0)

            def assertions(self, prediction, target):
                torch.testing.assert_close(prediction.flatten(), torch.tensor([0., .25, 1.]))
                torch.testing.assert_close(target.flatten(), torch.tensor([.5, 1., 0.]))
                assert prediction.dtype == target.dtype == torch.float32
                assert prediction.shape == target.shape == (1, 3, 1, 1)

        def create(name, **settings):
            calls.append((name, settings))
            return Metric(name, settings)

        with patch.dict(sys.modules, {"pyiqa": types.SimpleNamespace(create_metric=create)}):
            metrics = build_quality_metrics("cpu")
        prediction = torch.tensor([-2., -.5, 2.], dtype=torch.float16).reshape(1, 3, 1, 1)
        target = torch.tensor([0., 2., -2.], dtype=torch.float16).reshape(1, 3, 1, 1)
        original = prediction.clone()
        values = compute_quality_metrics(prediction, target, metrics)
        self.assertEqual(tuple(values), METRIC_NAMES)
        self.assertEqual([v[1].get("test_y_channel") for v in calls], [True, True, False, False, None])
        self.assertTrue(all(v[1]["color_space"] == "ycbcr" for v in calls[:4]))
        self.assertTrue(all(not m.training for m in metrics.values()))
        self.assertEqual(values["psnr_y"], 1.)
        self.assertEqual(values["psnr_rgb"], 2.)
        self.assertEqual(values["ssim_y"], 1.)
        self.assertEqual(values["ssim_rgb"], 2.)
        self.assertTrue(all(p is seen[0][0] and t is seen[0][1] for p, t in seen))
        torch.testing.assert_close(prediction, original)


if __name__ == "__main__":
    unittest.main()
