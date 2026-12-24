"""共用的归一化、掩码和主音频对齐小工具喵。"""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from ..audio import MasterAudio, remove_dc
from ..timeline import merge_intervals


def _normalized_with_gain(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """去直流后把样本归一到 -20 dBFS 左右，并返回应用过的增益喵。"""
    centered = remove_dc(samples)
    # 空输入直接原样返回，免得后面除零
    if len(centered) == 0:
        return centered.astype(np.float32), 1.0
    rms = float(np.sqrt(np.mean(np.square(centered, dtype=np.float64))))
    peak = float(np.max(np.abs(centered)))
    # 全静音或近乎全静音的输入不放大底噪，直接返回全零
    if rms <= 1e-9 or peak <= 1e-9:
        return np.zeros_like(centered, dtype=np.float32), 1.0
    # 目标 RMS 为 -20 dBFS，峰值上限不超过 -1 dBFS
    target_rms = 10.0 ** (-20.0 / 20.0)
    peak_ceiling = 10.0 ** (-1.0 / 20.0)
    gain = min(target_rms / rms, peak_ceiling / peak)
    scaled = np.ascontiguousarray(np.clip(centered * gain, -1.0, 1.0), dtype=np.float32)
    return scaled, float(gain)


def _relative_rms(samples: np.ndarray, reference: np.ndarray) -> float:
    """返回 `samples` 相对 `reference` 的 RMS 比值；参考段无能量时返回 0 喵。"""
    left = remove_dc(samples).astype(np.float64)
    right = remove_dc(reference).astype(np.float64)
    denominator = float(np.sqrt(np.mean(right * right))) if len(right) else 0.0
    if denominator <= 1e-12:
        return 0.0
    numerator = float(np.sqrt(np.mean(left * left))) if len(left) else 0.0
    return numerator / denominator


def _fade_regions(
    samples: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
    *,
    fade_ms: float,
) -> np.ndarray:
    """只保留给定时间区间内的样本，并在两端加上升余弦淡入淡出喵。"""
    result = np.zeros(len(samples), dtype=np.float32)
    fade_samples = max(0, round(fade_ms * sample_rate / 1000.0))
    for start, end in merge_intervals(intervals):
        # 先把时间边界钳到有效采样范围内，再处理空区间
        first = max(0, min(len(samples), round(start * sample_rate)))
        last = max(first, min(len(samples), round(end * sample_rate)))
        if last <= first:
            continue
        chunk = np.array(samples[first:last], dtype=np.float32, copy=True)
        # 淡入淡出宽度不能超过片段长度的一半，否则两端的斜坡会打架
        fade = min(fade_samples, len(chunk) // 2)
        if fade > 0:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))).astype(
                np.float32
            )
            chunk[:fade] *= ramp
            chunk[-fade:] *= ramp[::-1]
        result[first:last] = chunk
    return result


def _frame_activity_intervals(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 100.0,
    hop_ms: float = 50.0,
    relative_floor_db: float = 35.0,
    absolute_floor_dbfs: float | None = None,
    min_duration_seconds: float = 0.10,
    merge_gap_seconds: float = 0.20,
) -> tuple[tuple[float, float], ...]:
    """基于能量返回某一分离 stem 的活跃区间列表，没有活跃段就返回空元组喵。

    相对门限跟着 stem 里较响的部分走，可选的绝对门限则防止安静残差铺底
    变成整段都有声。把短暂停顿合并起来可得到整句大小的 clip，又不会留下
    大段静音。
    """
    # 空输入、非法采样率或纯静音直接返回空，省掉后面的计算
    if len(samples) == 0 or sample_rate <= 0:
        return ()
    audio = remove_dc(samples).astype(np.float64)
    if not np.any(np.abs(audio) > 1e-12):
        return ()
    frame_samples = min(
        len(audio),
        max(1, round(frame_ms * sample_rate / 1000.0)),
    )
    hop_samples = max(1, round(hop_ms * sample_rate / 1000.0))
    starts = list(range(0, max(1, len(audio) - frame_samples + 1), hop_samples))
    last_start = len(audio) - frame_samples
    # 保证最后一帧对齐到音频末尾，不留下未覆盖的尾巴
    if starts[-1] != last_start:
        starts.append(last_start)
    starts_array = np.asarray(starts, dtype=np.int64)
    # 用前缀和 O(1) 地算每帧的均值与平方均值
    cumulative = np.concatenate(([0.0], np.cumsum(audio)))
    cumulative_square = np.concatenate(([0.0], np.cumsum(np.square(audio))))
    sums = cumulative[starts_array + frame_samples] - cumulative[starts_array]
    squared_sums = (
        cumulative_square[starts_array + frame_samples]
        - cumulative_square[starts_array]
    )
    # 每帧先减掉自身均值，免得稀疏 clip 的全局直流偏移把静音帧也算成活跃
    energies = np.maximum(
        0.0,
        squared_sums / float(frame_samples) - np.square(sums / float(frame_samples)),
    )
    levels = 10.0 * np.log10(np.maximum(energies, 1e-20))
    # 直接以最响帧为基准，门限相对它下移；若改用若干帧的次序统计量，
    # stem 里只剩一小段边界瞬态时数字静音可能变成基准，结果整段补零尾巴
    # 都会被判成「活跃」
    reference_level = float(np.max(levels))
    threshold = reference_level - relative_floor_db
    if absolute_floor_dbfs is not None:
        threshold = max(threshold, absolute_floor_dbfs)
    active = levels >= threshold
    if not np.any(active):
        return ()

    # 把连续的活跃帧合并成时间段，起止时间都换算成秒
    frame_intervals: list[tuple[float, float]] = []
    active_indices = np.flatnonzero(active)
    run_start = int(active_indices[0])
    previous = run_start
    for index in active_indices[1:].tolist():
        if index != previous + 1:
            frame_intervals.append(
                (
                    starts[run_start] / sample_rate,
                    min(
                        len(audio),
                        starts[previous] + frame_samples,
                    )
                    / sample_rate,
                )
            )
            run_start = index
        previous = index
    frame_intervals.append(
        (
            starts[run_start] / sample_rate,
            min(len(audio), starts[previous] + frame_samples) / sample_rate,
        )
    )
    return tuple(
        merge_intervals(
            frame_intervals,
            max_gap_seconds=merge_gap_seconds,
            min_duration_seconds=min_duration_seconds,
        )
    )


def _active_rms_dbfs(
    samples: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
) -> float | None:
    """只统计稀疏 clip 覆盖的样本，返回其 RMS 的 dBFS 值；没有有效样本返回 None 喵。"""
    active_energy = 0.0
    active_samples = 0
    for start, end in merge_intervals(intervals):
        first = max(0, min(len(samples), round(start * sample_rate)))
        last = max(first, min(len(samples), round(end * sample_rate)))
        if last <= first:
            continue
        chunk = np.asarray(samples[first:last], dtype=np.float64)
        active_energy += float(np.sum(chunk * chunk))
        active_samples += last - first
    # 区间全空或能量为零时没有可报告的电平
    if active_samples == 0 or active_energy <= 0.0:
        return None
    rms = float(np.sqrt(active_energy / active_samples))
    return float(20.0 * np.log10(rms)) if rms > 0.0 else None


def _resample_to_master(
    samples: np.ndarray, source_rate: int, master: MasterAudio
) -> np.ndarray:
    """把样本重采样并补零/截断到主音频的采样率与帧数，返回连续的 float32 数组喵。"""
    audio = np.asarray(samples, dtype=np.float32)
    if source_rate != master.sample_rate and len(audio):
        # 用最大公约数化简上下采样比，避免无理近似
        divisor = gcd(int(source_rate), int(master.sample_rate))
        audio = resample_poly(
            audio,
            int(master.sample_rate) // divisor,
            int(source_rate) // divisor,
        ).astype(np.float32)
    # 不够长就尾部补零，太长就截掉，保证与主音频逐帧对齐
    if len(audio) < master.frame_count:
        audio = np.pad(audio, (0, master.frame_count - len(audio)))
    return np.ascontiguousarray(audio[: master.frame_count], dtype=np.float32)
