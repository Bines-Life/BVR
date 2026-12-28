"""Phase-aligned partial reads of sparse, seekable timeline WAVs for offline ASR."""

from __future__ import annotations

from collections.abc import Iterable
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import load_audio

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


def split_long_region(samples, start, end):
    while end - start > 30 * RATE:
        tail = start + 25 * RATE
        frames = samples[tail : start + 30 * RATE].reshape(-1, RATE // 50)
        cut = (
            tail
            + int(np.argmin(np.mean(np.square(frames), axis=1))) * (RATE // 50)
            + RATE // 100
        )
        yield start, cut
        start = cut
    yield start, end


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
        sr = f.samplerate
        divisor = gcd(sr, RATE)
        up, down = RATE // divisor, sr // divisor
        length = (f.frames * up + down - 1) // down
        spans = padded_regions(length, regions)
        # Full reads are simpler and cheaper on short/dense tracks. Only build *sparse* windows.
        if length < 5 * RATE or sum(end - start for start, end in spans) > 0.4 * length:
            return None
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
            data = load_audio((raw, sr), target_rate=RATE).samples
            offset = lo * up // down
            cropped = data[start - offset : end - offset].copy()
            if len(cropped) != end - start:
                return None
            for a, b in split_long_region(cropped, 0, len(cropped)):
                result.append((start + a, cropped[a:b]))
        return result, f.frames / sr
