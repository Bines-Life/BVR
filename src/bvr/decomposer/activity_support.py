"""在实际采样时间轴上核对不同窗口位置和不同音轨中的说话人数。"""

from __future__ import annotations

import numpy as np

from .context import _DecomposerContext


def shared_activity(
    engine: _DecomposerContext,
    signals: list[np.ndarray],
    expected: tuple[int, ...],
    *,
    fixed_slots: bool = False,
) -> np.ndarray | None:
    """返回所有观测都达到目标人数的采样点。出现更多人或网格缺失则放弃。"""
    diarizer = engine._diarizer
    if diarizer is None or not signals or len(signals) != len(expected):
        return None
    size = len(signals[0])
    if not size or any(x.shape != (size,) or not np.isfinite(x).all() for x in signals):
        return None
    rate = engine.sample_rate
    common = np.ones(size, dtype=bool)
    for offset in (0, rate):
        reading = diarizer.local_activity(signals, offset)
        if reading is None:
            return None
        labels, centers, hop = reading
        if (
            centers.ndim != 1
            or not centers.size
            or centers.dtype.kind not in "iu"
            or labels.ndim != 3
            or labels.shape[:2] != (len(signals), len(centers))
            or not np.all((labels == 0) | (labels == 1))
            or not 0 < hop <= 0.04
        ):
            return None
        step = round(hop * rate)
        if (
            step < 1
            or np.any(centers < 0)
            or np.any(centers >= size)
            or not np.all(np.diff(centers) == step)
        ):
            return None
        count = labels.sum(axis=2)
        target = np.asarray(expected)[:, None]
        if np.any(count > target) or (
            fixed_slots
            and not np.array_equal(labels.any(axis=1).sum(axis=1), target[:, 0])
        ):
            return None
        mask = np.zeros(size, dtype=bool)
        for center in centers[(count == target).all(axis=0)]:
            start = int(center) - step // 2
            mask[max(0, start) : min(size, start + step)] = True
        common &= mask
    return common
