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
    """Return energy-backed active intervals for one extracted stem.

    The relative floor follows the loud part of the stem while the optional
    absolute floor keeps quiet residual beds from turning into full-length
    clips.  Merging short pauses keeps utterance-sized clips without retaining
    long stretches of silence.
    """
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
    if starts[-1] != last_start:
        starts.append(last_start)
    starts_array = np.asarray(starts, dtype=np.int64)
    cumulative = np.concatenate(([0.0], np.cumsum(audio)))
    cumulative_square = np.concatenate(([0.0], np.cumsum(np.square(audio))))
    sums = cumulative[starts_array + frame_samples] - cumulative[starts_array]
    squared_sums = (
        cumulative_square[starts_array + frame_samples]
        - cumulative_square[starts_array]
    )
    # Subtract each frame's own mean so a sparse clip's global DC offset does
    # not make every silent frame look active.
    energies = np.maximum(
        0.0,
        squared_sums / float(frame_samples) - np.square(sums / float(frame_samples)),
    )
    levels = 10.0 * np.log10(np.maximum(energies, 1e-20))
    # Follow the loudest frame while keeping the floor relative to that level.
    # Taking an order statistic over several frames lets digital silence become
    # the reference when a stem contains only a short boundary transient,
    # which turns the entire padded tail into "activity".
    reference_level = float(np.max(levels))
    threshold = reference_level - relative_floor_db
    if absolute_floor_dbfs is not None:
        threshold = max(threshold, absolute_floor_dbfs)
    active = levels >= threshold
    if not np.any(active):
        return ()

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
