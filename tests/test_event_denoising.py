"""覆盖推理开关、原始时间精度、共享过滤集合和过滤前分箱边界。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from dataloaders.event_denoising import add_event_denoising_arguments, spatiotemporal_support_mask
from dataloaders.sde_event_film_dataset import SDEEventFilmDataset
from dataloaders.sde_event_structure_dataset import (
    refinement_polarity_voxel, structure_voxel, StructureEventConfig,
)


class EventDenoisingTest(unittest.TestCase):
    def test_mask_matches_independent_pairwise_definition_and_units(self):
        rng = np.random.default_rng(9)
        raw = np.column_stack((np.sort(rng.integers(0, 20000, 200)),
                               rng.integers(0, 8, 200), rng.integers(0, 8, 200),
                               rng.choice([-1, 0, 1], 200))).astype(np.int64)
        raw[:, 0] += 10**15
        old = np.zeros(len(raw), bool)
        for ms in (1, 2, 5):
            expected = np.array([any(
                max(abs(int(a[1]-b[1])), abs(int(a[2]-b[2]))) == 1
                and (a[3] > 0) == (b[3] > 0) and abs(int(a[0]-b[0])) <= ms*1000
                for b in raw) for a in raw])
            actual = spatiotemporal_support_mask(raw, 8, 8, ms)
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(np.all(~old | actual))
            old = actual
        us = np.array([[10**15, 1, 1, 1], [10**15+1000, 2, 1, 1]], dtype=np.int64)
        self.assertTrue(spatiotemporal_support_mask(us, 4, 4, 1).all())  # 包含阈值边界和未来支持。
        self.assertFalse(spatiotemporal_support_mask(us, 4, 4, .999).any())
        np.testing.assert_array_equal(spatiotemporal_support_mask(us, 4, 4, 1),
                                      spatiotemporal_support_mask(us* [1000,1,1,1], 4, 4, 1, "ns"))
        for other in ([100,1,1,1], [100,2,1,0], [100,3,1,1]):
            raw = np.array([[0,1,1,1], other], dtype=np.int64)
            self.assertFalse(spatiotemporal_support_mask(raw, 4, 4, 1).any())
        self.assertEqual(spatiotemporal_support_mask(np.empty((0,4), np.int64),4,4,1).size,0)

    def test_cli_default_zero_and_invalid(self):
        p = argparse.ArgumentParser()
        add_event_denoising_arguments(p)
        self.assertEqual(p.parse_args([]).event_denoise_ms, 0)
        self.assertEqual(p.parse_args(['--event_denoise_ms','0']).event_denoise_ms, 0)
        self.assertEqual(p.parse_args(['--event_denoise_ms','2.5']).event_denoise_ms, 2.5)
        for value in ('-1', 'nan', 'inf'):
            with self.assertRaises(SystemExit):
                p.parse_args(['--event_denoise_ms',value])

    @staticmethod
    def raw():
        t = 10**15
        # 删除首末孤立事件后，中间两点仍必须落在原第三箱，而不是第一/末箱。
        return np.array([[t,0,0,1], [t+5000,2,2,1], [t+5100,3,2,1],
                         [t+10000,7,7,0]], dtype=np.int64)

    def test_dataset_default_parity_and_shared_idea9_mask(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);low=root/'i_1/low';gt=root/'i_1/normal'
            low.mkdir(parents=True);gt.mkdir()
            for path in (low/'1.png',gt/'2.png'):
                Image.fromarray(np.zeros((8,8,3), np.uint8)).save(path)
            np.savez(low/'1.npz', self.raw())
            args = dict(image_size=8, return_raw_event_voxel=True, refinement_encoder='idea9')
            original = SDEEventFilmDataset('test', argparse.Namespace(**args), str(root))[0]
            disabled = SDEEventFilmDataset('test', argparse.Namespace(**args,event_denoise_ms=0), str(root))[0]
            self.assertEqual(original.keys(), disabled.keys())
            for key in original:
                if torch.is_tensor(original[key]):self.assertTrue(torch.equal(original[key],disabled[key]),key)
            enabled = SDEEventFilmDataset('test', argparse.Namespace(**args,event_denoise_ms=1), str(root))[0]
            v = enabled['event_voxel_raw']
            self.assertEqual(v.sum(), 2)
            self.assertEqual(v[2].sum(), 2)
            self.assertEqual(enabled['events_refinement'][:5].count_nonzero(), 2)
            self.assertEqual(enabled['events_refinement'][2].count_nonzero(), 2)
            self.assertEqual(enabled['events_refinement'][5:].count_nonzero(), 0)
            with self.assertRaisesRegex(ValueError,'inference-only'):
                SDEEventFilmDataset('train', argparse.Namespace(**args,event_denoise_ms=1), str(root))
            np.savez(low/'1.npz', np.zeros((5,8,8),np.float32))
            with self.assertRaisesRegex(ValueError,'raw'):
                SDEEventFilmDataset('test', argparse.Namespace(**args,event_denoise_ms=1),str(root))[0]

    def test_polarity_and_structure_clocks_and_empty_filter(self):
        raw = torch.from_numpy(self.raw())
        geom = dict(scale=1,top=0,left=0,crop_h=8,crop_w=8,flip=False,image_size=8,
                    event_denoise_ms=1,event_denoise_time_unit='us')
        v = refinement_polarity_voxel(raw,geom)
        self.assertEqual(v.count_nonzero(),2)
        self.assertEqual(v[2].count_nonzero(),2)
        sv = structure_voxel(raw,None,geom,StructureEventConfig())
        self.assertEqual(sv[2].count_nonzero(),2)
        self.assertTrue(torch.equal(refinement_polarity_voxel(raw,dict(geom,flip=True)),v.flip(-1)))
        self.assertEqual(refinement_polarity_voxel(raw[[0,-1]],geom).count_nonzero(),0)
        ds=object.__new__(SDEEventFilmDataset);ds.event_bins=ds.event_channels=5
        ds.event_denoise_ms=1;ds.event_denoise_time_unit='us'
        self.assertEqual(ds._crop_event(raw[[0,-1]],0,0,8,8).count_nonzero(),0)
        # 原始首末点在裁区外：生成器保留裁区时钟，idea9保留完整分片时钟。
        crop = dict(geom,top=1,left=1,crop_h=4,crop_w=4,image_size=4)
        signed = ds._crop_event(raw,1,1,4,4)
        polarity = refinement_polarity_voxel(raw,crop)
        self.assertEqual(signed[0].sum(),1)
        self.assertEqual(signed[4].sum(),1)
        self.assertEqual(polarity[2].count_nonzero(),2)


if __name__ == '__main__':
    unittest.main()
