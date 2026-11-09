"""已配对 SDSD-EvLight 数据的索引、帧筛选与原始事件校验，不改写源数据。"""
import json
from pathlib import Path

import numpy as np

FRAME_POLICIES = ('all', 'evlight_code', 'evlight_readme')


def add_sdsd_arguments(parser):
    parser.add_argument('--sdsd_frame_policy', choices=FRAME_POLICIES, default='evlight_code',
                        help='SDSD only: default EvLight [3:-2]; optionally all frames or trim three at both ends.')


def find_sdsd_root(split_root):
    """仅识别用户已准备的根目录协议，不把普通 SDE 目录误判为 SDSD。"""
    path = Path(split_root).resolve()
    root = path.parent.parent
    if (path.name in ('train', 'test') and path.parent.name in ('indoor', 'outdoor')
            and (root / 'manifest.jsonl').is_file()
            and (root / 'preparation_summary.json').is_file()):
        return root
    return None


def keep_frame(index, count, policy):
    if policy not in FRAME_POLICIES:
        raise ValueError(f'Unknown SDSD frame policy: {policy}')
    return policy == 'all' or 3 <= index < count - (2 if policy == 'evlight_code' else 3)


def scan_sdsd(split_root, policy='evlight_code'):
    """按 manifest 的明确三元组配对，禁止缺事件时静默退化为零事件。"""
    split_root = Path(split_root).resolve()
    root = find_sdsd_root(split_root)
    if root is None:
        raise ValueError(f'Expected prepared SDSD indoor|outdoor/train|test root: {split_root}')
    groups = {}
    with (root / 'manifest.jsonl').open(encoding='utf-8-sig') as handle:
        for line in handle:
            row = json.loads(line)
            if (row['subset'], row['split']) == (split_root.parent.name, split_root.name):
                groups.setdefault(row['scene'], []).append(row)
    if not groups:
        raise ValueError(f'No SDSD manifest rows for {split_root}')
    selected = []
    for scene, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r['index'])
        if [r['index'] for r in rows] != list(range(len(rows))):
            raise ValueError(f'Noncontiguous or duplicate manifest indices: {scene}')
        expected = {'low': set(), 'normal': set()}
        for row in rows:
            if row['scene_frames'] != len(rows):
                raise ValueError(f'Scene count mismatch: {scene}')
            paths = {}
            for key, folder, suffix in (('low_path','low','.png'), ('normal_path','normal','.png'), ('event_path','low','.npz')):
                # 与唯一预期路径逐项比较，不逐文件解析真实路径，降低网络盘扫描开销。
                path = root / row[key]
                wanted = split_root / scene / folder / (row['stem'] + suffix)
                if path != wanted or not path.is_file():
                    raise ValueError(f'Missing or mismatched SDSD pair: {path}')
                expected[folder].add(path.name)
                paths[key] = str(path)
            if keep_frame(row['index'], len(rows), policy):
                selected.append(dict(row, **paths))
        # 多余图像/事件也会改变排序语义，不能静默忽略。
        for folder, names in expected.items():
            actual = {p.name for p in (split_root / scene / folder).iterdir()
                      if p.suffix.lower() in ('.png', '.npz')}
            if names != actual:
                raise ValueError(f'Extra/missing files: {scene}/{folder}')
    return selected


def validate_raw_events(events, width=346, height=260):
    """保留 int64 时间精度；空流合法，坐标越界/乱序/非法极性立即报错。"""
    if events.ndim != 2 or events.shape[1] != 4 or events.dtype != np.int64:
        raise ValueError('SDSD events must be int64 [N,4]: timestamp,x,y,polarity')
    if len(events) == 0:
        return
    if (np.any(events[1:, 0] < events[:-1, 0])
            or np.any(events[:, 1] < 0) or np.any(events[:, 1] >= width)
            or np.any(events[:, 2] < 0) or np.any(events[:, 2] >= height)
            or not np.isin(events[:, 3], (0, 1)).all()):
        raise ValueError('Invalid SDSD event timestamps, coordinates or polarity')
