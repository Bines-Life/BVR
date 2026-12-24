"""紧挨语音检测的轻弱起音，只有在独立空间证据支持时才保留喵。

左右两耳和 side 通道都要在对应小窗里与目标波形一致，否则宁可不扩展边界。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .types import _SpeechCandidate


def supported_edges(
    candidate: _SpeechCandidate,
    signal: np.ndarray,
    ears: np.ndarray,
    gains: np.ndarray,
    side_left: np.ndarray,
    pan: float,
    rate: int,
    fade_ms: float,
) -> _SpeechCandidate:
    """按独立空间支持扩展候选的活动范围，返回更新了 audio 与 clips 的新候选喵。

    只在已有 clip 周围 ±0.45 s 内、且至少持续 0.06 s 的区间才会被加进来。
    """
    # 以 20 ms 为一块（`tiles` 的最小粒度）做逐块比较。
    width = max(1, round(0.02 * rate))

    def tiles(x):
        """把波形按 `width` 切成不重叠的小块，末尾用零补齐成整数块喵。"""
        return np.pad(x, (0, -len(x) % width)).reshape(-1, width)

    ref = tiles(signal)
    power = (ref**2).sum(1)

    def agrees(image, scale):
        """判断 `image` 在每块上是否与 `ref * scale` 幅度、相位都吻合，返回布尔数组喵。"""
        target = ref * scale
        obs = tiles(image)
        p = (target**2).sum(1)
        q = (obs**2).sum(1)
        # 相关 > 0.80，且两路能量比在 0.25～4 倍之间，才算同一声源。
        return (
            ((target * obs).sum(1) > 0.80 * np.sqrt(p * q))
            & (q > 0.25 * p)
            & (q < 4 * p)
        )

    # 左右耳各自与对应增益比较；side 只在 |pan| >= 0.20（偏得够多）时参与。
    left, right = [agrees(ear, g) for ear, g in zip(ears, gains, strict=True)]
    spatial = agrees(side_left, pan) if abs(pan) >= 0.20 else np.zeros_like(left)
    # 取增益较大的那只耳朵作主证据，再要求「双耳一致或空间一致」，且能量高于 -45 dB 门限。
    loud = left if gains[0] > gains[1] else right
    supported = (
        loud
        & ((left & right) | spatial)
        & (power > max(width * 1e-6, power.max() * 10 ** (-45 / 10)))
    )
    # `near` 标记距离任一现有 clip 不超过 0.45 s 的块，范围外的支持块不予采纳。
    near = np.zeros_like(supported)
    for a, b, _ in candidate.clips:
        near[
            max(0, int((a - 0.45) * rate / width)) : int(
                np.ceil((b + 0.45) * rate / width)
            )
        ] = True
    # 对布尔序列求差分，上升沿是 1、下降沿是 -1，正好圈出连续的 supported 区间。
    edges = np.diff(np.r_[False, supported & near, False].astype(int))
    spans = [(a, b) for a, b, _ in candidate.clips]
    for start, end in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
    ):
        # 短于 0.06 s 的零碎支持块不收，免得把毛刺当成起音。
        if (end - start) * width >= 0.06 * rate:
            spans.append(
                (int(start) * width / rate, min(int(end) * width, len(signal)) / rate)
            )
    spans = merge_intervals(spans)
    return replace(
        candidate,
        audio=_fade_regions(signal, rate, spans, fade_ms=fade_ms),
        clips=tuple((a, b, candidate.confidence) for a, b in spans),
    )
