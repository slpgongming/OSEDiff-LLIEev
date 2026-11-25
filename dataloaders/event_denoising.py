"""推理用时空一致性过滤：同极性、8 邻域、双向时间支持；不依赖额外 JIT 库。"""

import argparse
import math

import numpy as np


def nonnegative_milliseconds(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("event_denoise_ms must be finite and >= 0.")
    return value


def add_event_denoising_arguments(parser):
    parser.add_argument(
        "--event_denoise_ms", type=nonnegative_milliseconds, default=0.0,
        help="推理时空一致性去噪的前后时间阈值，单位 ms；默认/0 关闭。",
    )
    parser.add_argument(
        "--event_denoise_time_unit", choices=("us", "ns", "ms"), default="us",
        help="原始事件时间戳单位；默认 us 对应 SDE，其他数据须指定实际单位。",
    )


def spatiotemporal_support_mask(events, height, width, threshold_ms, time_unit="us"):
    """返回 [N] 保留掩码；输入为裁剪后的原始 [t,x,y,p]，时间保持 int64。

    在每个相邻像素的时间序列中查找 [t-dt,t+dt] 内的同极性事件。
    查询整个分片，等价于先前实验的正反向时间表；同像素重复不构成支持。
    """
    threshold_ms = nonnegative_milliseconds(threshold_ms)
    if time_unit not in ("ms", "us", "ns"):
        raise ValueError("event_denoise_time_unit must be ms, us or ns.")
    events = np.asarray(events)
    if threshold_ms == 0:
        return np.ones(len(events), dtype=bool)
    if events.ndim != 2 or events.shape[1] != 4 or events.dtype != np.int64:
        raise ValueError("Event denoising requires raw int64 [N,4] events, not precomputed voxels.")
    if not len(events):
        return np.zeros(0, dtype=bool)
    t, x, y, p = events.T
    if (np.any(t[1:] < t[:-1]) or np.any(x < 0) or np.any(x >= width)
            or np.any(y < 0) or np.any(y >= height) or not np.isin(p, (-1, 0, 1)).all()):
        raise ValueError("Event denoising needs sorted timestamps and valid coordinates/polarity.")
    ticks = threshold_ms * {"ms": 1, "us": 1000, "ns": 1000000}[time_unit]
    if not math.isfinite(ticks) or ticks > np.iinfo(np.int64).max:
        raise ValueError("Event denoising threshold exceeds int64 timestamp range.")
    dt = int(ticks)  # 整数时钟内 <= 浮点阈值，等价于向下取整。
    if int(t[0]) - dt < np.iinfo(np.int64).min or int(t[-1]) + dt > np.iinfo(np.int64).max:
        raise ValueError("Event denoising timestamp window overflows int64.")
    # 结构化键避免将 1e15 级绝对时间压为 float，或将位置与时间相乘导致溢出。
    dtype = np.dtype([("pixel", np.int64), ("time", np.int64)])
    keys = np.empty(len(events), dtype=dtype)
    keys["pixel"] = (y * width + x) * 2 + (p > 0)
    keys["time"] = t
    keys.sort(order=("pixel", "time"))
    query = np.empty(len(events), dtype=dtype)
    query["time"] = t - dt
    keep = np.zeros(len(events), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            nx, ny = x + dx, y + dy
            valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
            query["pixel"] = (ny * width + nx) * 2 + (p > 0)
            pos = np.searchsorted(keys, query)
            valid &= pos < len(keys)
            pos = pos.clip(0, len(keys) - 1)
            keep |= valid & (keys["pixel"][pos] == query["pixel"]) & (keys["time"][pos] <= t + dt)
    return keep
