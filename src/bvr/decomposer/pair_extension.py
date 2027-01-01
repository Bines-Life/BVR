"""仅在另一位说话人完整保留时，评估可单独修复的选区边缘。"""

from __future__ import annotations

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .types import _SpeechCandidate


def single_extension(
    guide: _SpeechCandidate,
    proposal: _SpeechCandidate,
    change: np.ndarray,
    regions: list[tuple[float, float]],
    rate: int,
    fade_ms: float,
) -> tuple[np.ndarray, list[tuple[float, float]]] | None:
    """只接上已确认语句缺失的一端，不能在两个旧片段之间拼接或凭空增加一整句。"""
    claimed = np.zeros(len(change), dtype=bool)
    spans = [(a, b) for a, b, _ in guide.clips]
    for a, b in spans:
        claimed[round(a * rate) : round(b * rate)] = True
    fresh = np.zeros_like(claimed)
    for a, b, _ in proposal.clips:
        fresh[round(a * rate) : round(b * rate)] = True
    edges = np.diff(np.r_[False, fresh & ~claimed, False].astype(int))
    choices = []
    for lo, hi in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
    ):
        # 完整选区必须和旧残差超限的窗口重叠，不允许从一段话里挑几个有利的小格。
        start, end = int(lo) / rate, int(hi) / rate
        if not any(start < b and end > a for a, b in regions):
            continue
        left = lo > 0 and claimed[lo - 1]
        right = hi < len(change) and claimed[hi]
        if bool(left) == bool(right):
            return None
        choices.append((start, end))
    if len(choices) != 1:
        return None
    joined = merge_intervals([*spans, *choices])
    if len(joined) != len(spans):
        return None
    return _fade_regions(change, rate, choices, fade_ms=fade_ms), joined


def verified_partial(
    x: np.ndarray, before: np.ndarray, after: np.ndarray, touched: np.ndarray, rate: int
) -> bool:
    """严格复核实际改动及其左右整窗，原有远处缺口只能原样保留。"""
    width = round(0.32 * rate)
    if (
        not touched.any()
        or not np.array_equal(before[~touched], after[~touched])
        or np.linalg.norm(after) > 0.20 * np.linalg.norm(x)
    ):
        return False
    # 逐采样点滑动，避免缺音落在两个窗口交界。保留原起点的尾部补零窗，
    # 静音下限仍按原来的全轨、原始 320 ms 网格计算。
    starts = np.union1d(np.arange(len(x) - width + 1), np.arange(0, len(x), width))
    ends = np.minimum(starts + width, len(x))

    def powers(u):
        s = np.cumsum(np.r_[0.0, np.square(u, dtype=np.float64)])
        return s[ends] - s[starts]

    energy = powers(x)
    limit = 0.09 * np.maximum(energy, 0.01 * energy[starts % width == 0].max())
    prior = powers(before)
    current = powers(after)
    changed = np.cumsum(np.r_[0, touched])
    nearby = (
        changed[np.minimum(len(x), ends + width)]
        != changed[np.maximum(0, starts - width)]
    )
    return bool(
        np.any(nearby & (prior > limit)) and np.all(current[nearby] <= limit[nearby])
    )
