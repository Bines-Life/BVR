"""在离线识别窗口内尝试抵消稳定的离散反射，不改变录音或 VAD 时钟。"""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from ..decomposer.echo_filter import EchoPath, _fit, _stationary, _whiten


def _reflection_peak(samples: np.ndarray, rate: int) -> tuple[int, float]:
    """取整个识别窗口的实倒谱峰，大于半秒的延迟不视作室内反射。"""
    n = next_fast_len(2 * len(samples))
    power = np.abs(rfft(samples.astype(np.float64), n)) ** 2
    floor = max(1e-24, float(power.max()) * 1e-9)
    cepstrum = irfft(np.log(np.maximum(power, floor)), n)
    lo, hi = round(0.03 * rate), round(0.5 * rate)
    peak = lo + int(np.argmax(np.abs(cepstrum[lo : hi + 1])))
    return peak, abs(float(cepstrum[peak]))


def _replayed_blocks(wet: np.ndarray, lag: int, rate: int) -> bool:
    """逐包重播也有稳定倒谱峰，但原音频中的成对小段几乎是彼此的拷贝。"""
    width = rate // 200
    stop = (len(wet) - lag) // width * width
    before = wet[:stop].reshape(-1, width)
    after = wet[lag : lag + stop].reshape(-1, width)
    energy = np.sum(before * before, axis=1)
    later = np.sum(after * after, axis=1)
    cross = np.sum(before * after, axis=1)
    # 对准 5 ms 片段。至少一半的直达能量被纯拷贝解释时放弃反滤，
    # 避免相邻块在较大的观察窗中看起来像同时发声。
    copied = cross**2 > 0.90 * energy * later
    return bool(energy[copied].sum() >= 0.5 * energy.sum())


def _supported(dry: np.ndarray, path: EchoPath, rate: int) -> bool:
    """防止将一次复读、脉冲或中途改变的路径当作贯穿整句的回声。"""
    lag, gain = max(path.taps, key=lambda tap: abs(tap[1]))
    white = _whiten(dry, rate)
    direct, later = white[:-lag], white[lag:]
    # 若两声完全错开，反滤可能恰好把第二声整段消掉。要求还原后的直达声
    # 在主反射对应的时间里仍有一定重叠，并且分布在多个 40 ms 小窗。
    width = round(0.04 * rate)
    stop = len(direct) // width * width
    first, second = (
        np.sum(segment[:stop].reshape(-1, width) ** 2, axis=1)
        for segment in (direct, later)
    )
    overlap = np.minimum(first, second)
    energy = float(first.sum())
    if (
        energy <= 1e-12
        or overlap.sum() < 0.065 * energy
        or np.count_nonzero(overlap > 0.001 * first.max()) < 8
    ):
        return False
    # 反滤后的语音不应还有系统性的同延迟相关。至少三个独立半秒窗支持，
    # 避免让开头一段特别响的声音主导整个窗口。
    width = rate // 2
    stop = len(direct) // width * width
    a, b = (segment[:stop].reshape(-1, width) for segment in (direct, later))
    power = np.sum(a * a, axis=1)
    active = power > 0.03 * power.max()
    cross = np.abs(np.sum(a * b, axis=1))
    agrees = active & (cross < min(0.18, 0.60 * abs(gain)) * power)
    count = np.count_nonzero(agrees)
    return bool(count >= 3 and count >= 0.75 * np.count_nonzero(active))


def reduce_window_echo(samples: np.ndarray, rate: int) -> np.ndarray:
    """只在有多段证据的 2 至 30 秒识别窗内，用最多两个反射点还原等长语音。"""
    if not 2 * rate <= len(samples) <= 30 * rate:
        return samples
    peak = float(np.max(np.abs(samples)))
    if not 1e-6 < peak <= 2.0:
        return samples
    taps: dict[int, float] = {}
    dry = samples
    path = None
    white = None
    for threshold in (0.17, 0.11):
        lag, prominence = _reflection_peak(dry, rate)
        if prominence < threshold:
            break
        if any(abs(previous - lag) <= 4 for previous in taps):
            return samples
        if _replayed_blocks(samples, lag, rate):
            return samples
        if white is None:
            white = _whiten(samples, rate)
        taps[lag] = 0.0
        path = _fit(white, taps)
        if path is None or abs(taps[lag]) < 0.085:
            return samples
        dry = path.invert(samples)
    if (
        path is None
        or max(abs(g) for g in taps.values()) < 0.20
        or not _stationary(dry, path, rate)
        or not _supported(dry, path, rate)
    ):
        return samples
    # 只整体衰减，避免局部削峰。逆滤始终返回新数组。
    dry /= max(1.0, float(np.max(np.abs(dry))))
    return dry
