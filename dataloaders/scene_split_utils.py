"""场景级数据划分工具：供 Stage 1 (LowLightDataset) 与 Stage 2/3 (SDEEventFilmDataset) 共用。"""

import json


VALID_SCENE_SUBSETS = ("all", "train", "validation", "calibration")


def add_scene_split_arguments(parser):
    parser.add_argument(
        "--scene_split",
        type=str,
        default=None,
        help="可选 scene_split.json 路径（包含 train/validation/calibration 场景列表），用于严格场景隔离。",
    )
    parser.add_argument(
        "--scene_subset",
        type=str,
        default="all",
        choices=list(VALID_SCENE_SUBSETS),
        help="配合 --scene_split 使用的子集名称：all/train/validation/calibration；默认 all。",
    )


def resolve_allowed_scenes(scene_split_path, scene_subset="all"):
    """解析允许的场景名集合；未指定 scene_split 或 subset='all' 时返回 None。"""
    subset = str(scene_subset or "all").strip().lower()
    if subset not in VALID_SCENE_SUBSETS:
        raise ValueError(f"Unsupported scene_subset={scene_subset!r}; expected one of {VALID_SCENE_SUBSETS}.")
    if not scene_split_path or subset == "all":
        return None
    with open(scene_split_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if subset not in data:
        raise ValueError(
            f"Scene split file {scene_split_path!r} has no key {subset!r}; available={sorted(data)}."
        )
    scenes = {str(s) for s in data[subset]}
    if not scenes:
        raise ValueError(f"Scene split {scene_split_path!r}[{subset!r}] is empty.")
    return scenes
