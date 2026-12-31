"""共用的归一化、掩码和主音频对齐小工具喵。"""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from ..audio import MasterAudio, normalize_level_with_gain, remove_dc
from ..config import EngineConfig
from ..embedding import SpeakerEmbedder, extract_windows, weighted_aggregate
from ..timeline import merge_intervals

# 声纹模型的全上下文推理内存随输入时长增长；分解流程里超过 8 秒就改走定长窗口聚合喵。
_BOUNDED_EMBED_MAX_SECONDS = 8.0
# 滑动统计一次处理的窗口数，避免整段 float64 中间矩阵喵。
_WINDOW_STAT_BATCH = 256
_AUDIO_CHUNK_SAMPLES = 262_144


def _embed_bounded(
    embedder: SpeakerEmbedder,
    samples: np.ndarray,
    config: EngineConfig | None = None,
    sample_rate: int = 16000,
) -> np.ndarray:
    """对短音频直接全上下文取声纹，对长音频改用滑窗加权聚合控制内存喵。"""
    audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    if len(audio) <= round(_BOUNDED_EMBED_MAX_SECONDS * sample_rate):
        return embedder.embed(audio, sample_rate)
    windows = extract_windows(embedder, audio, config or EngineConfig())
    if not windows:
        raise ValueError("无法从空音频提取声纹")
    return weighted_aggregate(
        [window.embedding for window in windows],
        [window.weight for window in windows],
    )


def _embed_engine_bounded(
    engine: Any,
    samples: np.ndarray,
    sample_rate: int | None = None,
    *,
    embedder: SpeakerEmbedder | None = None,
    config: EngineConfig | None = None,
) -> np.ndarray:
    """为真实引擎和测试替身提供统一的有界声纹入口喵。"""
    rate = int(
        getattr(engine, "sample_rate", 16000) if sample_rate is None else sample_rate
    )
    target = embedder if embedder is not None else getattr(engine, "_embedder", None)
    if target is None:
        raise AttributeError("engine 缺少 _embedder")
    cfg = config if config is not None else getattr(engine, "_engine_config", None)
    if not isinstance(cfg, EngineConfig):
        cfg = getattr(engine, "config", None)
    if not isinstance(cfg, EngineConfig):
        cfg = EngineConfig()
    return _embed_bounded(target, samples, cfg, rate)


def _normalized_with_gain(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """去直流后把样本归一到 -20 dBFS 左右，并返回应用过的增益喵。"""
    return normalize_level_with_gain(
        samples,
        target_rms_dbfs=-20.0,
        peak_ceiling_dbfs=-1.0,
    )


def _centered_rms(samples: np.ndarray) -> float:
    """分块计算去直流后的 RMS，避免整段 float64 副本喵。"""
    flat = np.asarray(samples).reshape(-1)
    if len(flat) == 0:
        return 0.0
    mean = float(np.mean(flat, dtype=np.float64))
    energy = 0.0
    for start in range(0, len(flat), _AUDIO_CHUNK_SAMPLES):
        chunk = (
            np.asarray(flat[start : start + _AUDIO_CHUNK_SAMPLES], dtype=np.float64)
            - mean
        )
        energy += float(np.dot(chunk, chunk))
    return float(np.sqrt(energy / len(flat)))


def _relative_rms(samples: np.ndarray, reference: np.ndarray) -> float:
    """返回 `samples` 相对 `reference` 的 RMS 比值；参考段无能量时返回 0 喵。"""
    denominator = _centered_rms(reference)
    if denominator <= 1e-12:
        return 0.0
    return _centered_rms(samples) / denominator


def _window_variances(
    samples: np.ndarray,
    starts: np.ndarray,
    frame_samples: int,
) -> np.ndarray:
    """按帧起点分块计算窗内方差，内存只随批大小增长喵。"""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(starts) == 0:
        return np.zeros(0, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(audio, frame_samples)
    energies = np.empty(len(starts), dtype=np.float64)
    for batch_start in range(0, len(starts), _WINDOW_STAT_BATCH):
        batch_end = min(len(starts), batch_start + _WINDOW_STAT_BATCH)
        batch = windows[starts[batch_start:batch_end]]
        sums = np.sum(batch, axis=1, dtype=np.float64)
        squared = np.sum(np.square(batch, dtype=np.float64), axis=1)
        means = sums / float(frame_samples)
        energies[batch_start:batch_end] = np.maximum(
            0.0,
            squared / float(frame_samples) - means * means,
        )
    return energies


def _has_signal_above(samples: np.ndarray, threshold: float) -> bool:
    """分块判断是否至少有一个样本超过阈值喵。"""
    flat = np.asarray(samples).reshape(-1)
    for start in range(0, len(flat), _AUDIO_CHUNK_SAMPLES):
        if bool(np.any(np.abs(flat[start : start + _AUDIO_CHUNK_SAMPLES]) > threshold)):
            return True
    return False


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
    audio = remove_dc(samples)
    if not _has_signal_above(audio, 1e-12):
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
    # 每帧先减掉自身均值，免得稀疏 clip 的全局直流偏移把静音帧也算成活跃
    energies = _window_variances(audio, starts_array, frame_samples)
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
        flat = np.asarray(samples[first:last]).reshape(-1)
        for offset in range(0, len(flat), _AUDIO_CHUNK_SAMPLES):
            chunk = np.asarray(
                flat[offset : offset + _AUDIO_CHUNK_SAMPLES], dtype=np.float64
            )
            active_energy += float(np.dot(chunk, chunk))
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
        ).astype(np.float32, copy=False)
    # 不够长就尾部补零，太长就截掉，保证与主音频逐帧对齐
    if len(audio) < master.frame_count:
        audio = np.pad(audio, (0, master.frame_count - len(audio)))
    return np.ascontiguousarray(audio[: master.frame_count], dtype=np.float32)
