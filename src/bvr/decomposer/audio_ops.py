"""Shared normalization, masking, and master-alignment helpers."""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from ..audio import MasterAudio, remove_dc
from ..timeline import merge_intervals


def _normalized_with_gain(samples: np.ndarray) -> tuple[np.ndarray, float]:
    centered = remove_dc(samples)
    if len(centered) == 0:
        return centered.astype(np.float32), 1.0
    rms = float(np.sqrt(np.mean(np.square(centered, dtype=np.float64))))
    peak = float(np.max(np.abs(centered)))
    if rms <= 1e-9 or peak <= 1e-9:
        return np.zeros_like(centered, dtype=np.float32), 1.0
    target_rms = 10.0 ** (-20.0 / 20.0)
    peak_ceiling = 10.0 ** (-1.0 / 20.0)
    gain = min(target_rms / rms, peak_ceiling / peak)
    scaled = np.ascontiguousarray(np.clip(centered * gain, -1.0, 1.0), dtype=np.float32)
    return scaled, float(gain)


def _relative_rms(samples: np.ndarray, reference: np.ndarray) -> float:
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
    result = np.zeros(len(samples), dtype=np.float32)
    fade_samples = max(0, round(fade_ms * sample_rate / 1000.0))
    for start, end in merge_intervals(intervals):
        first = max(0, min(len(samples), round(start * sample_rate)))
        last = max(first, min(len(samples), round(end * sample_rate)))
        if last <= first:
            continue
        chunk = np.array(samples[first:last], dtype=np.float32, copy=True)
        fade = min(fade_samples, len(chunk) // 2)
        if fade > 0:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))).astype(
                np.float32
            )
            chunk[:fade] *= ramp
            chunk[-fade:] *= ramp[::-1]
        result[first:last] = chunk
    return result


def _active_rms_dbfs(
    samples: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
) -> float | None:
    """Measure only the samples retained by a sparse set of clips."""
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
    if active_samples == 0 or active_energy <= 0.0:
        return None
    rms = float(np.sqrt(active_energy / active_samples))
    return float(20.0 * np.log10(rms)) if rms > 0.0 else None


def _resample_to_master(
    samples: np.ndarray, source_rate: int, master: MasterAudio
) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if source_rate != master.sample_rate and len(audio):
        divisor = gcd(int(source_rate), int(master.sample_rate))
        audio = resample_poly(
            audio,
            int(master.sample_rate) // divisor,
            int(source_rate) // divisor,
        ).astype(np.float32)
    if len(audio) < master.frame_count:
        audio = np.pad(audio, (0, master.frame_count - len(audio)))
    return np.ascontiguousarray(audio[: master.frame_count], dtype=np.float32)
