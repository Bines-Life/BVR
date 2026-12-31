"""Phase-aligned partial reads of sparse, seekable timeline WAVs for offline ASR."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import _analyze_pcm, _inverted_stereo, _polarity_dtype, _sample_rate

RATE = 16000


def padded_regions(
    length: int, regions: Iterable[tuple[int, int]]
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(regions):
        start, end = max(0, start), min(length, end)
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= RATE * 300 // 1000:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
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


def _stereo_blocks(f: sf.SoundFile, probe: int) -> Iterator[np.ndarray]:
    """先在待识别区域快速排除普通立体声，再分块核验整个录音。"""
    dtype = _polarity_dtype(f)
    f.seek(probe)
    yield f.read(8192, dtype=dtype, always_2d=True)
    f.seek(0)
    yield from f.blocks(blocksize=65536, dtype=dtype, always_2d=True)


def sparse_windows(
    path: Path, regions: list[tuple[int, int]]
) -> tuple[list[tuple[int, np.ndarray]], float] | None:
    if path.suffix.lower() != ".wav":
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
        result = []
        # scipy resample_poly's default filter extends 10*max(up,down) on each side,
        # measured on the upsampled grid. Align lo to a polyphase period so sample 0
        # of our subrange lands exactly on the same output grid as a full-file read.
        guard = (12 * max(up, down) + up - 1) // up + 1
        for start, end in spans:
            lo = max(0, ((start * down // up - guard) // down) * down)
            hi = min(f.frames, (end * down + up - 1) // up + guard)
            f.seek(lo)
            raw = f.read(hi - lo, dtype="float32", always_2d=True)
            data = _analyze_pcm(raw, sr, RATE, inverted=inverted).samples
            offset = lo * up // down
            cropped = data[start - offset : end - offset].copy()
            if len(cropped) != end - start:
                return None
            for a, b in split_long_region(cropped, 0, len(cropped)):
                result.append((start + a, cropped[a:b]))
        return result, f.frames / sr
