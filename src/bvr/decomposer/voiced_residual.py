"""只保留已独立识别的片段里持续的浊音谐波，其他一律滤掉喵。

这里只对原频谱做遮罩，不去合成音高，也不会把清音补成浊音～
"""

import numpy as np
from scipy.signal import butter, find_peaks, istft, sosfiltfilt, stft


def _period(frame, lags):
    """在候选 lag 里找最短的强周期，找不到返回 0。

    归一化自相关峰值需 >= max(0.80, 0.90 × 最大值)，避免选到两把声音共享的次谐波喵。
    """
    power = np.r_[0.0, np.cumsum(frame * frame)]
    n = len(frame)
    corr = np.correlate(frame, frame, "full")[n - 1 + lags] / np.sqrt(
        np.maximum(1e-13, power[n - lags] * (power[-1] - power[lags]))
    )
    # 选最短的强周期，避免掉进两个声音共用的次谐波里
    good = find_peaks(corr)[0]
    good = good[corr[good] >= max(0.80, 0.90 * corr.max())]
    return lags[good[0]] if good.size else 0


def sustained_voice(part, rate):
    """对原始频谱做谐波遮罩，不合成音高也不补清音。

    太短的片段直接返回全零，结果与 ``part`` 等长、dtype 为 float32 喵。
    """
    # 帧长 45ms、hop 10ms，帧长要足够覆盖最低基频的多个周期
    frame, hop = round(0.045 * rate), round(0.010 * rate)
    if len(part) < 2 * frame:
        return np.zeros_like(part)
    # 带通 90～3200Hz 再滤，减少低频和高频对周期估计的干扰
    signal = sosfiltfilt(
        butter(3, [90, 3200], fs=rate, btype="bandpass", output="sos"), part
    )
    # 前后各补一点，保证按 hop 切窗时与 STFT 帧对齐
    signal = np.pad(signal, (frame // 2, frame // 2 + hop))
    freq, times, spectrum = stft(
        part, rate, nperseg=frame, noverlap=frame - hop, nfft=2048
    )
    # lag 范围对应 65～480Hz 的基频
    lags = np.arange(rate // 480, rate // 65)
    windows = [signal[i * hop : i * hop + frame] for i in range(len(times))]
    # 能量低于最强帧 12% 的窗不参与基频估计，避免把底噪当周期
    floor = 0.12 * max(np.linalg.norm(w) for w in windows)
    mask = np.zeros_like(spectrum.real)
    runs = []
    for i, window in enumerate(windows):
        lag = _period(window, lags) if np.linalg.norm(window) > floor else 0
        if not lag:
            continue
        pitch = rate / lag
        # 帧不连续或音高跳变超过约 6% 就切新的一段连续 run
        if (
            not runs
            or i != runs[-1][-1][0] + 1
            or abs(np.log2(pitch / runs[-1][-1][1])) > 0.09
        ):
            runs.append([])
        runs[-1].append((i, pitch))
    for run in runs:
        # 少于 6 帧（约 60ms）的连续段视为瞬态噪声，不当作持续的浊音
        if len(run) < 6:
            continue
        for i, pitch in run:
            harmonic = np.round(freq / pitch)
            # 谐波带宽随频率放宽，20Hz 起步，高频最多 pitch/4
            width = np.minimum(pitch * 0.25, 20 + 0.009 * freq)
            mask[:, i] = (harmonic > 0) * np.clip(
                1.5 - abs(freq - harmonic * pitch) / width, 0, 1
            )
    return istft(spectrum * mask, rate, nperseg=frame, noverlap=frame - hop, nfft=2048)[
        1
    ][: len(part)].astype("float32")
