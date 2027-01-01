"""在原时钟上按选区准备 ASR 窗口，稀疏 WAV 和完整读取使用相同的采样边界。"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import replace
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from .._paths import audio_file
from ..audio import (
    AudioData,
    AudioInput,
    _analyze_pcm,
    _decode_channels,
    _inverted_stereo,
    _polarity_dtype,
    _sample_rate,
    load_audio,
)
from ..errors import AudioLoadError

RATE = 16000


def _merged_regions(
    regions: Iterable[tuple[int, int]], *, gap: int = 0
) -> list[tuple[int, int]]:
    """默认只并入重叠、相邻的选区。构造推理窗口时才容许短暂停顿。"""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(regions):
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _silence_outside(
    samples: np.ndarray,
    selected: list[tuple[int, int]],
    rate: int,
    offset: int = 0,
) -> None:
    """只改写自有缓冲。选区是 16 kHz 绝对坐标，offset 是当前采样率下的起点。"""
    # 稀疏读只扫本块涉及的选区。前一个选区可能延续到块内。
    first = max(0, bisect_left(selected, (offset * RATE // rate, 0)) - 1)
    cursor = 0
    for index in range(first, len(selected)):
        start, end = selected[index]
        # 半开区间 [start, end) 的两个端点都向上取整，排除起点之前的采样。
        left = (start * rate + RATE - 1) // RATE - offset
        right = (end * rate + RATE - 1) // RATE - offset
        if right <= 0:
            continue
        if left >= len(samples):
            break
        if left > cursor:
            samples[cursor:left] = 0
        cursor = right
        if cursor >= len(samples):
            return
    samples[cursor:] = 0


def clip_windows(
    source: AudioInput, regions: Iterable[tuple[int, int]]
) -> tuple[list[tuple[int, np.ndarray]], float]:
    """为显式选区保留原始时钟，补边和间隙不带入相邻发言。"""
    bound = audio_file(source) if isinstance(source, (str, Path)) else None
    regions = list(regions)
    if bound is not None:
        if audio_file(bound.requested) != bound:
            raise AudioLoadError(f"读取选区期间音频文件已更改：{bound.requested}")
        source = bound.access
        sparse = sparse_windows(source, regions, isolate=True)
        if sparse is not None:
            return sparse

    data, rate, inverted = _decode_channels(source)
    borrowed = isinstance(source, AudioData) and rate == RATE
    if isinstance(source, AudioData):
        # 同采样率时只复制需要改写的推理窗口，避免复制宿主的整条长录音。
        audio = replace(source, samples=data[:, 0] if borrowed else data[:, 0].copy())
    else:
        # 按整条录音的声道关系下混，先保留原采样率。
        audio = _analyze_pcm(data, rate, rate, inverted=inverted)
    selected = _merged_regions(regions)
    if rate != RATE:
        # 先在源采样率清零，避免多相滤波把选区外声音带进来。
        _silence_outside(audio.samples, selected, rate)
        audio = load_audio(audio, target_rate=RATE)
    result: list[tuple[int, np.ndarray]] = []
    for start, end in padded_regions(len(audio.samples), selected):
        chunk = audio.samples[start:end]
        result.extend(
            _split_block(chunk.copy() if borrowed else chunk, start, selected)
        )
    duration = audio.source_duration_seconds
    return result, audio.duration_seconds if duration is None else duration


def padded_regions(
    length: int, regions: Iterable[tuple[int, int]]
) -> list[tuple[int, int]]:
    bounded = ((max(0, start), min(length, end)) for start, end in regions)
    merged = _merged_regions(bounded, gap=RATE * 300 // 1000)
    return [(max(0, a - RATE // 10), min(length, b + RATE // 10)) for a, b in merged]


def split_long_region(
    samples: np.ndarray, start: int, end: int
) -> Iterator[tuple[int, int]]:
    """在 25 至 30 秒内选低能量切点，避免留下单独送入模型的极短尾段。"""
    frame = RATE // 50
    while end - start > 30 * RATE:
        tail = start + 25 * RATE
        # 切点位于 20 ms 帧的中心。给尾段保留至少半秒上下文，避免
        # 30 秒附近的短暂停顿把最后几个采样单独切成不足 25 ms 的窗口。
        latest = min(start + 30 * RATE, end - RATE // 2 + frame // 2)
        count = (latest - tail) // frame
        frames = samples[tail : tail + count * frame].reshape(-1, frame)
        cut = (
            tail
            + int(np.argmin(np.mean(np.square(frames), axis=1))) * frame
            + frame // 2
        )
        yield start, cut
        start = cut
    yield start, end


def _split_block(
    samples: np.ndarray, offset: int, selected: list[tuple[int, int]] | None
) -> Iterator[tuple[int, np.ndarray]]:
    if selected is not None:
        # 在 16 kHz 时钟上清除留白和越过边界的滤波振铃，再决定长句切点。
        _silence_outside(samples, selected, RATE, offset)
    for start, end in split_long_region(samples, 0, len(samples)):
        yield offset + start, samples[start:end]


def _stereo_blocks(f: sf.SoundFile, probe: int) -> Iterator[np.ndarray]:
    """先在待识别区域快速排除普通立体声，再分块核验整个录音。"""
    dtype = _polarity_dtype(f)
    f.seek(probe)
    yield f.read(8192, dtype=dtype, always_2d=True)
    f.seek(0)
    yield from f.blocks(blocksize=65536, dtype=dtype, always_2d=True)


def sparse_windows(
    path: Path, regions: list[tuple[int, int]], *, isolate: bool = False
) -> tuple[list[tuple[int, np.ndarray]], float] | None:
    """按整轨时钟读带上下文的窗口。显式选区转写时只保留上下文的时长。"""
    if path.suffix.lower() != ".wav" or not path.is_file():
        return None
    try:
        f = sf.SoundFile(path)
    except (sf.LibsndfileError, OSError):
        return None
    with f:
        if f.format not in ("WAV", "WAVEX", "RF64") or f.frames <= 0:
            return None
        sr = _sample_rate(f.samplerate)
        divisor = gcd(sr, RATE)
        up, down = RATE // divisor, sr // divisor
        length = (f.frames * up + down - 1) // down
        spans = padded_regions(length, regions)
        # Full reads are simpler and cheaper on short/dense tracks. Only build *sparse* windows.
        if length < 5 * RATE or sum(end - start for start, end in spans) > 0.4 * length:
            return None
        inverted = False
        if spans and f.channels == 2:
            start, end = spans[0]
            probe = min(f.frames - 1, (start + end) * down // (2 * up))
            inverted = _inverted_stereo(_stereo_blocks(f, probe))
        selected = _merged_regions(regions) if isolate else None
        result: list[tuple[int, np.ndarray]] = []
        for start, end in spans:
            cropped = aligned_samples(f, start, end, inverted, selected)
            if len(cropped) != end - start:
                return None
            result.extend(_split_block(cropped, start, selected))
        return result, f.frames / sr


def aligned_samples(
    f: sf.SoundFile,
    start: int,
    end: int,
    inverted: bool,
    selected: list[tuple[int, int]] | None,
    *,
    strict: bool = False,
) -> np.ndarray:
    """在整条音频的 16 kHz 时钟上读取一段，重采样前先排除选区外的声音。"""
    sr = _sample_rate(f.samplerate)
    divisor = gcd(sr, RATE)
    up, down = RATE // divisor, sr // divisor
    # 两种滤波器在较低采样率时钟上每侧均覆盖约 10 点，额外留出取整余量。
    # lo 对齐到完整相位周期，确保稀疏读取和整文件的目标采样时刻一致。
    guard = (12 * max(up, down) + up - 1) // up + 1 if sr != RATE else 0
    lo = max(0, ((start * down // up - guard) // down) * down)
    hi = min(f.frames, (end * down + up - 1) // up + guard)
    f.seek(lo)
    raw = f.read(hi - lo, dtype="float32", always_2d=True)
    if selected is not None and sr != RATE:
        _silence_outside(raw, selected, sr, lo)
    if strict and (len(raw) != hi - lo or not np.isfinite(raw).all()):
        raise AudioLoadError("选区内的音频不完整或包含非有限采样")
    data = _analyze_pcm(raw, sr, RATE, inverted=inverted).samples
    offset = lo * up // down
    return data[start - offset : end - offset].copy()
