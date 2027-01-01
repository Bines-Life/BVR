"""更新同一位说话人的可靠原轨时，优先保留可能丢失的短音。"""

from __future__ import annotations

import numpy as np

from .._audio_clock import finite_real, integer
from .band_coverage import band_signals, preserves_speech_bands
from .guide_coverage import preserves_speech, projection_windows


def _protection(
    before: np.ndarray, proposal: np.ndarray, rate: int, fade: int
) -> np.ndarray:
    """三个频带共用逐点最大保护量，避免单独替换某个频带导致相位变化。"""
    n = len(before)
    weights = np.zeros(n, dtype=np.float64)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
    bands = band_signals(np.stack((before, proposal)), rate)
    for old, new in ((before, proposal), *bands):
        for width, starts, energy, margin, reference in projection_windows(
            old, new, rate, before
        ):
            lost = (energy > 1e-4 * reference.max()) & (margin < 0)
            for i in np.flatnonzero(lost):
                # 该窗同向投影 p 低于 0.5。混回原声的最小比例满足
                # p*(1-w)+w = 0.55，给过渡区与滤波相邻窗留 0.05 余量。
                # 用半幅余量计算，避免很弱的窗先除以一个极小的能量。
                w = (0.05 * energy[i] - margin[i]) / (0.5 * energy[i] - margin[i])
                lo = int(starts[i])
                hi = lo + width
                left = max(0, lo - fade)
                right = min(n, hi + fade)
                weights[lo:hi] = np.maximum(weights[lo:hi], w)
                if fade:
                    weights[left:lo] = np.maximum(
                        weights[left:lo], w * ramp[fade - (lo - left) :]
                    )
                    weights[hi:right] = np.maximum(
                        weights[hi:right], w * ramp[::-1][: right - hi]
                    )
    return weights


def protect_anchor(
    before: np.ndarray, proposal: np.ndarray, *, rate: int, fade_ms: float
) -> np.ndarray | None:
    """只处理同一个已对齐的强锚，调用方仍需核验身份、活动与实际重建。

    在低于半幅的窗中对原声和提案作凸组合。区间边缘最多过渡一个
    80 ms 窗。重叠取最大权重，不保证滤波后局部投影仍然达标，
    因此最后用正式的全频和分频判据重新验成品，失败则放弃。
    """
    try:
        rate = integer(rate, "rate")
        duration = finite_real(fade_ms, "fade_ms")
    except ValueError:
        return None
    if (
        rate != 16000
        or duration < 0
        or any(
            not isinstance(y, np.ndarray)
            or np.ma.isMaskedArray(y)
            or y.ndim != 1
            or y.dtype != np.float32
            or not np.isfinite(y).all()
            for y in (before, proposal)
        )
        or before.shape != proposal.shape
        or not round(0.08 * rate) <= len(before) <= 8 * rate
    ):
        return None
    old = before.astype(np.float64)
    new = proposal.astype(np.float64)
    # 与常规可保留的导轨使用同样的正相关和相对误差标准。
    norm = np.linalg.norm(new)
    if (
        old @ new <= 0.955 * np.linalg.norm(old) * norm
        or np.linalg.norm(new - old) >= 0.30 * norm
    ):
        return None
    fade = round(min(duration, 80.0) * rate / 1000)
    w = _protection(before, proposal, rate, fade)
    result = (old * w + new * (1 - w)).astype(np.float32)
    if not preserves_speech(before, result, rate) or not preserves_speech_bands(
        before, result, rate
    ):
        return None
    return result
