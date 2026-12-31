"""离线语音检测和分轨复核共用的短帧基音检测。"""

from __future__ import annotations

import numpy as np


def pitch_periods(
    samples: np.ndarray, rate: int, min_energy: float
) -> np.ndarray | None:
    """返回 75–500 Hz 各候选周期的归一化自相关，低能量帧无证据。"""
    frame = samples.astype(np.float64)
    frame -= frame.mean()
    if frame @ frame <= min_energy:
        return None
    size = len(frame)
    corr = np.correlate(frame, frame, mode="full")[size - 1 : size + rate // 75]
    # 自相关须先过零再回升，排除缓慢漂移。
    corr = corr / corr[0]
    corr[np.minimum.accumulate(corr) > 0] = 0
    return corr[rate // 500 :]
