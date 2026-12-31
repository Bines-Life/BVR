"""在实际采样时间轴上核对不同窗口位置和不同音轨中的说话人数。"""

from __future__ import annotations

import numpy as np

from ..separation.pair_activity import valid_pair_activity
from .context import _DecomposerContext


def shared_activity(
    engine: _DecomposerContext,
    signals: list[np.ndarray],
    expected: tuple[int, ...],
    *,
    fixed_slots: tuple[int, ...] = (),
    explicit_pair: bool = False,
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
    pair = explicit_pair and engine.config.num_speakers == 2
    if pair and not callable(getattr(diarizer, "pair_activity", None)):
        return None
    read = diarizer.pair_activity if pair else diarizer.local_activity
    for offset in (0, rate):
        reading = read(signals, offset)
        if pair and not valid_pair_activity(reading, len(signals), size, offset):
            return None
        if not isinstance(reading, tuple) or len(reading) != 3:
            return None
        labels, centers, hop = reading
        if (
            not isinstance(centers, np.ndarray)
            or not isinstance(labels, np.ndarray)
            or centers.ndim != 1
            or not centers.size
            or centers.dtype.kind not in "iu"
            or labels.ndim != 3
            # 绑定的 pyannote 3.0 返回三个可轮换的槽位。只返回两列时
            # 无法据此排除第三人在两人重叠期间接替其中一个人。
            or labels.shape != (len(signals), len(centers), 3)
            or labels.dtype.kind not in "biuf"
            or not np.all((labels == 0) | (labels == 1))
            or not isinstance(hop, (int, float, np.floating))
            or not 0 < hop <= 0.04
        ):
            return None
        step = round(hop * rate)
        if (
            step < 1
            or abs(hop * rate - step) > 1e-4
            # 16k 模型第一帧中心在 495，帧移 270。在首尾各容许
            # 两步感受野边界，禁止只提供中间一截来证明整段没有换人。
            or int(centers[0]) > 2 * step
            or size - int(centers[-1]) > 2 * step
            or np.any(centers < 0)
            or np.any(centers >= size)
            or not np.all(np.diff(centers) == step)
        ):
            return None
        count = labels.sum(axis=2)
        target = np.asarray(expected)[:, None]
        # pyannote 的同帧人数有上限。还要检查指定输入在整窗内是否
        # 轮流激活了更多说话人，避免两个人同时发声时漏掉换人的第三个。
        if np.any(count > target) or any(
            labels[i].any(axis=0).sum() != expected[i] for i in fixed_slots
        ):
            return None
        mask = np.zeros(size, dtype=bool)
        for center in centers[(count == target).all(axis=0)]:
            start = int(center) - step // 2
            mask[max(0, start) : min(size, start + step)] = True
        common &= mask
    return common
