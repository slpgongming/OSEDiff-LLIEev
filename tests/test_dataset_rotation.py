"""检查直角旋转在 RGB、GT、各事件视图之间的同步，以及测试集不抽取随机参数。"""

import argparse
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch

from dataloaders.lle_dataset import LowLightDataset
from dataloaders.sde_event_film_dataset import SDEEventFilmDataset
from dataloaders.sde_event_structure_dataset import (
    SDEEventStructureDataset, StructureEventConfig,
)


@pytest.fixture
def sample_root(tmp_path):
    # 非对称像素及不同时间/极性的事件，可暴露转向、翻转顺序及通道错位。
    low = tmp_path / "scene" / "low"
    normal = tmp_path / "scene" / "normal"
    low.mkdir(parents=True)
    normal.mkdir()
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    Image.fromarray(image).save(low / "1000.png")
    Image.fromarray(image + 40).save(normal / "1001.png")
    events = np.array([[960, 2, 1, 1], [990, 4, 2, 0],
                       [1010, 3, 4, 1], [1040, 5, 3, -1]], dtype=np.int64)
    np.savez(low / "1000.npz", events)
    return tmp_path


def load_with_geometry(dataset, augmentation):
    # 固定非零裁剪位置，确保各视图共享五选一操作，且不再独立抽样翻转。
    with patch("random.randint", side_effect=[1, 2]), \
            patch("random.random", side_effect=AssertionError("independent flip")), \
            patch("random.randrange", return_value=augmentation) as rotation:
        output = dataset[0]
    rotation.assert_called_once_with(5)
    return output


@pytest.mark.parametrize("augmentation", range(5))
@pytest.mark.parametrize("mode", ["idea9", "idea4_compatible", "fixed_window"])
def test_all_event_views_share_rotation(sample_root, augmentation, mode):
    args = argparse.Namespace(image_size=4, refinement_encoder="idea9",
                              return_geometry=True, return_raw_event_voxel=True)
    if mode == "idea9":
        dataset = SDEEventFilmDataset("train", args, str(sample_root))
    else:
        config = (StructureEventConfig() if mode == "idea4_compatible" else
                  StructureEventConfig("us", 50, 50, mode="fixed_window"))
        dataset = SDEEventStructureDataset("train", args, config, str(sample_root))
    baseline = load_with_geometry(dataset, 0)
    actual = load_with_geometry(dataset, augmentation)
    flip = augmentation == 4
    k = augmentation if augmentation < 4 else 0
    keys = ["conditioning_pixel_values", "output_pixel_values", "events",
            "events_refinement", "event_voxel_raw"]
    if mode != "idea9":
        keys.append("events_structure")
    for key in keys:
        expected = baseline[key].numpy()
        if flip:
            expected = np.flip(expected, axis=-1)
        expected = np.rot90(expected, k, axes=(-2, -1)).copy()
        np.testing.assert_array_equal(actual[key].numpy(), expected)
    assert actual["geometry"]["rot90_k"] == k
    assert actual["geometry"]["flip"] == flip


@pytest.mark.parametrize("split", ["train", "test"])
def test_precomputed_voxel_and_test_split(sample_root, split):
    dataset = SDEEventFilmDataset(split, argparse.Namespace(image_size=4, return_geometry=True),
                                  str(sample_root))
    rgb = torch.arange(3 * 6 * 8).reshape(3, 6, 8).float()
    voxel = torch.arange(5 * 6 * 8).reshape(5, 6, 8).float()
    if split == "train":
        with patch("random.randint", side_effect=[1, 2]), \
                patch("random.random", side_effect=AssertionError("independent flip")), \
                patch("random.randrange", return_value=1):
            low, gt, event, geometry = dataset._aligned_preprocess(rgb, rgb, voxel, 8, 6, True)
        # 逆时针 90 度把裁剪的右上角移到左上角，不能额外翻转。
        assert low[0, 0, 0] == rgb[0, 1, 5]
        assert event[0, 0, 0] == voxel[0, 1, 5]
        assert geometry["rot90_k"] == 1
        torch.testing.assert_close(low, gt)
    else:
        with patch("random.randint", side_effect=AssertionError("random test crop")), \
                patch("random.random", side_effect=AssertionError("random test flip")), \
                patch("random.randrange", side_effect=AssertionError("random test rotation")):
            a, b = dataset[0], dataset[0]
        assert a["geometry"]["rot90_k"] == 0
        for key in ("conditioning_pixel_values", "output_pixel_values", "events", "events_refinement"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


@pytest.mark.parametrize("augmentation", range(5))
def test_rgb_only_rotation_keeps_pair_aligned(augmentation):
    dataset = object.__new__(LowLightDataset)
    dataset.args = argparse.Namespace(image_size=4)
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    with patch("torch.rand", side_effect=AssertionError("independent flip")), \
            patch("torch.randint", side_effect=[torch.tensor([1]), torch.tensor([2]),
                                               torch.tensor([augmentation])]) as draw:
        low, gt = dataset._train_augment(Image.fromarray(image), Image.fromarray(image + 40))
    assert draw.call_args.args == (0, 5, (1,))
    crop = image[1:5, 2:6]
    expected = (np.flip(crop, axis=1) if augmentation == 4 else
                np.rot90(crop, augmentation)).copy()
    np.testing.assert_array_equal(np.asarray(low), expected)
    np.testing.assert_array_equal(np.asarray(gt), expected + 40)
