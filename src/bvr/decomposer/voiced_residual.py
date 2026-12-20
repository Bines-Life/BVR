"""Keep only sustained voiced harmonics of an independently identified fragment."""

import numpy as np
from scipy.signal import butter, find_peaks, istft, sosfiltfilt, stft


def _period(frame, lags):
    power = np.r_[0.0, np.cumsum(frame * frame)]
    n = len(frame)
    corr = np.correlate(frame, frame, "full")[n - 1 + lags] / np.sqrt(
        np.maximum(1e-13, power[n - lags] * (power[-1] - power[lags]))
    )
    # Pick the shortest strong period, not a subharmonic shared by two voices.
    good = find_peaks(corr)[0]
    good = good[corr[good] >= max(0.80, 0.90 * corr.max())]
    return lags[good[0]] if good.size else 0


def sustained_voice(part, rate):
    """Mask the original spectrum; never synthesize a pitch or fill unvoiced sounds."""
    frame, hop = round(0.045 * rate), round(0.010 * rate)
    if len(part) < 2 * frame:
        return np.zeros_like(part)
    signal = sosfiltfilt(
        butter(3, [90, 3200], fs=rate, btype="bandpass", output="sos"), part
    )
    signal = np.pad(signal, (frame // 2, frame // 2 + hop))
    freq, times, spectrum = stft(
        part, rate, nperseg=frame, noverlap=frame - hop, nfft=2048
    )
    lags = np.arange(rate // 480, rate // 65)
    windows = [signal[i * hop : i * hop + frame] for i in range(len(times))]
    floor = 0.12 * max(np.linalg.norm(w) for w in windows)
    mask = np.zeros_like(spectrum.real)
    runs = []
    for i, window in enumerate(windows):
        lag = _period(window, lags) if np.linalg.norm(window) > floor else 0
        if not lag:
            continue
        pitch = rate / lag
        if (
            not runs
            or i != runs[-1][-1][0] + 1
            or abs(np.log2(pitch / runs[-1][-1][1])) > 0.09
        ):
            runs.append([])
        runs[-1].append((i, pitch))
    for run in runs:
        if len(run) < 6:
            continue
        for i, pitch in run:
            harmonic = np.round(freq / pitch)
            width = np.minimum(pitch * 0.25, 20 + 0.009 * freq)
            mask[:, i] = (harmonic > 0) * np.clip(
                1.5 - abs(freq - harmonic * pitch) / width, 0, 1
            )
    return istft(spectrum * mask, rate, nperseg=frame, noverlap=frame - hop, nfft=2048)[
        1
    ][: len(part)].astype("float32")
