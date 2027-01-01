"""分别核验旧轨较低频的发声与靠近窄带分离器上沿的辅音。"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .guide_coverage import preserves_speech


def _aligned(before: np.ndarray, after: np.ndarray, rate: int) -> bool:
    return (
        rate == 16000
        and all(
            isinstance(a, np.ndarray)
            and not np.ma.isMaskedArray(a)
            and a.ndim == 1
            and a.dtype.kind == "f"
            and np.isfinite(a).all()
            for a in (before, after)
        )
        and before.shape == after.shape
        and len(before) >= round(0.08 * rate)
    )


def band_signals(signals: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """在最后一维同时滤波多条已对齐的 16 kHz 信号，依次返回低频和高频。"""
    # SepFormer 在 8 kHz 下分离。以 3.2 kHz 为界，在上沿和低频分别
    # 比较同一时刻的原声分量。12 阶双向滤波让 2.8 kHz 的强音在高带
    # 衰减约 36 dB，避免掩盖较弱的齿音。仅用于复核，不写入成轨波形。
    if (
        rate != 16000
        or not isinstance(signals, np.ndarray)
        or np.ma.isMaskedArray(signals)
        or signals.ndim != 2
        or signals.dtype.kind != "f"
        or not np.isfinite(signals).all()
    ):
        raise ValueError("频带复核需要完整的 16 kHz 波形")
    low = butter(12, 3200, btype="lowpass", fs=rate, output="sos")
    high = butter(12, 3200, btype="highpass", fs=rate, output="sos")
    return sosfiltfilt(low, signals), sosfiltfilt(high, signals)


def preserves_band(
    before: np.ndarray,
    after: np.ndarray,
    rate: int,
    *,
    original: np.ndarray,
    relative_floor: float = 1e-4,
    all_offsets: bool = False,
) -> bool:
    """用全频原轨的同窗峰功率校准单个频带的短音保护。"""
    if rate != 16000 or original is None or not 0 < relative_floor < 1:
        return False
    return preserves_speech(
        before,
        after,
        rate,
        original=original,
        relative_floor=relative_floor,
        all_offsets=all_offsets,
    )


def preserves_speech_bands(
    before: np.ndarray,
    after: np.ndarray,
    rate: int,
    *,
    relative_floor: float = 1e-4,
    all_offsets: bool = False,
) -> bool:
    """按两个频带各自的混合波形检查保留程度，同一带内的成分仍可能互相掩盖。"""
    if not _aligned(before, after, rate):
        return False
    return all(
        preserves_band(
            old,
            new,
            rate,
            original=before,
            relative_floor=relative_floor,
            all_offsets=all_offsets,
        )
        for old, new in band_signals(np.stack((before, after)), rate)
    )
