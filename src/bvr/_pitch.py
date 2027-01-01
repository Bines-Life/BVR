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


def has_varying_pitch(local: np.ndarray, peak: float, rate: int) -> bool:
    """检查相邻 40 ms 帧中约 75–500 Hz 的周期，排除始终同频的嗡声。"""
    size = rate // 25
    previous = None
    common = None
    for start in range(0, len(local) - size + 1, size // 2):
        # 整帧的能量不及一个峰值样本时，不用它判断周期，避免放大脉冲间微噪声。
        periods = pitch_periods(local[start : start + size], rate, peak * peak)
        if periods is None:
            previous = None
            continue
        if previous is not None:
            pair = np.minimum(previous, periods)
            if pair.max() >= 0.5:
                # 允许同一周期的相关性有小幅起伏。只有出现无法由一个固定
                # 周期解释的多组有声帧，才视作发生了变调。
                matches = pair >= 0.4
                common = matches if common is None else common & matches
                if not common.any():
                    return True
        previous = periods
    return False
