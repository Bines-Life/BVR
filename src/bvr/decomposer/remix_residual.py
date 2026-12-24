"""只有在两个模型都在 residual 里听到时，才把 fragment group 缺掉的 speech 补回去喵。"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .audio_ops import _fade_regions
from .band_ownership import _smooth, _spec, _wave


def _align(groups, estimates):
    """给整段录音找同一个排列把 `estimates` 对齐到 `groups`，返回重排后的 estimates 喵。"""
    # 整段录音就用同一个对应关系，绝不让局部排列把说话人在短语边界上的对调藏起来。
    order = min(
        permutations(range(len(estimates)), len(groups)),
        key=lambda o: np.linalg.norm(groups - estimates[list(o)]),
    )
    return estimates[list(order)]


def supported_residual(mix, groups, narrow, wide, spans, rate, fade_ms):
    """只在 narrow 和 wide 都确认 residual 里有缺失语音的区域，给对应分组补上残差喵。"""
    # rem 是混音减去各组之和后的频谱残差；power 做平滑并夹了下限防除零
    rem = _spec(mix - groups.sum(axis=0))
    power = np.maximum(1e-14, _smooth(np.abs(rem) ** 2))

    def support(measured):
        """返回 measured 相对 groups 的缺失部分在残差上的投影比例，范围 [0, 1]。"""
        missing = _spec(_align(groups, measured) - groups)
        return np.clip(_smooth(np.real(missing * np.conj(rem))) / power, 0, 1)

    a, b = support(narrow), support(wide)
    result = groups.copy()
    for i, clips in enumerate(spans):
        if not clips:  # 原本完整的说话人一律不动。
            continue
        # 其他组里最强的支持度当对手，只有本组两个模型都超过对手的部分才补
        rivals = np.delete(np.maximum(a, b), i, axis=0).max(axis=0)
        fraction = np.maximum(0, np.minimum(a[i], b[i]) - rivals)
        result[i] += _fade_regions(
            _wave(rem * fraction, len(mix)), rate, clips, fade_ms=fade_ms
        )
    return result


def agreed_corrections(mix, groups, narrow, wide, spans, rate, fade_ms):
    """只有在两个独立修正相位一致时才改片段之和，返回修正结果和对齐后的 narrow、wide 喵。"""
    narrow, wide = _align(groups, narrow), _align(groups, wide)
    result = groups.copy()
    for i, clips in enumerate(spans):
        if not clips:
            continue
        n, w = _spec(narrow[i] - groups[i]), _spec(wide[i] - groups[i])
        # 支持度 = 两次修正的互相关能量 / 两者平均能量，再裁剪到 [0, 1]
        power = np.maximum(1e-14, 0.5 * _smooth(np.abs(n) ** 2 + np.abs(w) ** 2))
        support = np.clip(_smooth(np.real(n * np.conj(w))) / power, 0, 1)
        delta = _wave(support * (n + w) * 0.5, len(mix))
        result[i] += _fade_regions(delta, rate, clips, fade_ms=fade_ms)
    return result, narrow, wide
