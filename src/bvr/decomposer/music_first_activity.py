"""Music-first vocal activity detection and semantic region classification."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import remove_dc
from ..soundscape import SoundscapeFrame
from .constants import (
    _MUSIC_FIRST_ACTIVITY_GAP_SECONDS,
    _MUSIC_FIRST_ISOLATED_GUARD_SECONDS,
    _MUSIC_FIRST_ISOLATED_MIN_ACTIVITY_SECONDS,
    _MUSIC_FIRST_ISOLATED_RAW_ACTIVITY_SECONDS,
    _MUSIC_FIRST_ISOLATED_SPEECH_THRESHOLD,
    _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
    _MUSIC_FIRST_MUSIC_MERGE_GAP_SECONDS,
    _MUSIC_FIRST_RAW_ACTIVITY_SECONDS,
    _MUSIC_FIRST_SPEECH_MERGE_GAP_SECONDS,
    _MUSIC_FIRST_VOCAL_HOP_SECONDS,
    _MUSIC_FIRST_VOCAL_MIN_DBFS,
    _MUSIC_FIRST_VOCAL_RELATIVE_DB,
    _MUSIC_FIRST_VOCAL_WINDOW_SECONDS,
)
from .types import _ClassifiedVocalRegion


def _fit_music_stems(
    mixture: np.ndarray,
    vocals: np.ndarray,
    accompaniment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Fit Spleeter stems back to the mixture without changing their masks."""
    if len(mixture) == 0 or not (len(mixture) == len(vocals) == len(accompaniment)):
        return None
    matrix = np.stack(
        (
            remove_dc(vocals).astype(np.float64),
            remove_dc(accompaniment).astype(np.float64),
        ),
        axis=1,
    )
    target = remove_dc(mixture).astype(np.float64)
    coefficients, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    if coefficients.shape != (2,) or not np.all(np.isfinite(coefficients)):
        return None
    if np.any((np.abs(coefficients) < 0.10) | (np.abs(coefficients) > 10.0)):
        return None
    fitted_vocals = (vocals * float(coefficients[0])).astype(np.float32)
    fitted_accompaniment = (accompaniment * float(coefficients[1])).astype(np.float32)
    reconstructed = fitted_vocals.astype(np.float64) + fitted_accompaniment
    error = float(
        np.linalg.norm(target - reconstructed)
        / max(1e-12, float(np.linalg.norm(target)))
    )
    if not np.isfinite(error):
        return None
    return fitted_vocals, fitted_accompaniment, error


def _detect_vocal_activity(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    sample_rate: int,
    *,
    relative_threshold_db: float = _MUSIC_FIRST_VOCAL_RELATIVE_DB,
    merge_gap_seconds: float = _MUSIC_FIRST_ACTIVITY_GAP_SECONDS,
    min_raw_duration_seconds: float = _MUSIC_FIRST_RAW_ACTIVITY_SECONDS,
    min_duration_seconds: float = _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
) -> list[tuple[float, float]]:
    """Find coarse vocal runs before semantic speech/singing classification."""
    if len(vocals) == 0 or len(vocals) != len(accompaniment):
        return []
    window = max(1, round(_MUSIC_FIRST_VOCAL_WINDOW_SECONDS * sample_rate))
    hop = max(1, round(_MUSIC_FIRST_VOCAL_HOP_SECONDS * sample_rate))
    if len(vocals) < window:
        return []
    vocal64 = vocals.astype(np.float64)
    accompaniment64 = accompaniment.astype(np.float64)
    vocal_energy = np.concatenate(([0.0], np.cumsum(vocal64 * vocal64)))
    accompaniment_energy = np.concatenate(
        ([0.0], np.cumsum(accompaniment64 * accompaniment64))
    )
    active: list[tuple[int, int]] = []
    run_start: int | None = None
    for offset in range(0, len(vocals) - window + 1, hop):
        vocal_rms = float(
            np.sqrt(
                max(0.0, vocal_energy[offset + window] - vocal_energy[offset]) / window
            )
        )
        accompaniment_rms = float(
            np.sqrt(
                max(
                    0.0,
                    accompaniment_energy[offset + window]
                    - accompaniment_energy[offset],
                )
                / window
            )
        )
        vocal_db = 20.0 * np.log10(vocal_rms) if vocal_rms > 1e-12 else -120.0
        accompaniment_db = (
            20.0 * np.log10(accompaniment_rms) if accompaniment_rms > 1e-12 else -120.0
        )
        is_active = bool(
            vocal_db >= _MUSIC_FIRST_VOCAL_MIN_DBFS
            and vocal_db - accompaniment_db >= relative_threshold_db
        )
        if is_active and run_start is None:
            run_start = offset
        elif not is_active and run_start is not None:
            active.append((run_start, offset + window))
            run_start = None
    if run_start is not None:
        active.append((run_start, len(vocals)))

    merged: list[list[int]] = []
    max_gap = round(merge_gap_seconds * sample_rate)
    min_raw_duration = round(min_raw_duration_seconds * sample_rate)
    min_duration = round(min_duration_seconds * sample_rate)
    for start, end in active:
        if end - start < min_raw_duration:
            continue
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [
        (start / sample_rate, end / sample_rate)
        for start, end in merged
        if end - start >= min_duration
    ]


def _add_isolated_quiet_speech_activity(
    activity: Sequence[tuple[float, float]],
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    frames: Sequence[SoundscapeFrame],
    sample_rate: int,
) -> list[tuple[float, float]]:
    """Recover short, quiet speech islands without bridging known turns.

    The main activity detector deliberately favors precision around loud
    music. A short reply can satisfy the same relative level threshold while
    falling below the duration minima; recover only isolated islands whose
    semantic speech evidence is strong so low-level breaths, music artifacts,
    and the gap between two existing turns cannot fuse speakers together.
    """
    primary = list(activity)
    relaxed = _detect_vocal_activity(
        vocals,
        accompaniment,
        sample_rate,
        merge_gap_seconds=0.0,
        min_raw_duration_seconds=_MUSIC_FIRST_ISOLATED_RAW_ACTIVITY_SECONDS,
        min_duration_seconds=_MUSIC_FIRST_ISOLATED_MIN_ACTIVITY_SECONDS,
    )
    additions: list[tuple[float, float]] = []
    for start, end in relaxed:
        if any(
            start < existing_end + _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
            and end > existing_start - _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
            for existing_start, existing_end in primary
        ):
            continue
        speech_probability, _music_probability, _singing_probability = (
            _weighted_frame_scores(frames, start, end)
        )
        if speech_probability < _MUSIC_FIRST_ISOLATED_SPEECH_THRESHOLD:
            continue
        additions.append((start, end))
    return sorted([*primary, *additions])


def _weighted_frame_scores(
    frames: Sequence[SoundscapeFrame], start: float, end: float
) -> tuple[float, float, float]:
    speech = music = singing = total = 0.0
    for frame in frames:
        overlap = min(end, frame.end) - max(start, frame.start)
        if overlap <= 0.0:
            continue
        scores = dict(frame.scores)
        speech += frame.speech_probability * overlap
        music += scores.get("music", 0.0) * overlap
        singing += scores.get("singing", 0.0) * overlap
        total += overlap
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    return speech / total, music / total, singing / total


def _classify_vocal_regions(
    intervals: Sequence[tuple[float, float]],
    frames: Sequence[SoundscapeFrame],
    *,
    speech_threshold: float,
    event_threshold: float,
) -> list[_ClassifiedVocalRegion]:
    classified: list[_ClassifiedVocalRegion] = []
    for start, end in intervals:
        speech, music, singing = _weighted_frame_scores(frames, start, end)
        if speech >= speech_threshold:
            kind = "speech"
            confidence = speech
        elif singing >= event_threshold or music >= event_threshold:
            kind = "vocal_music"
            confidence = max(music, singing)
        else:
            kind = "other"
            confidence = max(0.0, 1.0 - max(speech, music, singing))
        classified.append(
            _ClassifiedVocalRegion(
                start=start,
                end=end,
                kind=kind,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                speech_probability=speech,
                music_probability=music,
                singing_probability=singing,
            )
        )
    return classified


def _merge_classified_vocal_regions(
    regions: Sequence[_ClassifiedVocalRegion],
) -> list[_ClassifiedVocalRegion]:
    merged: list[_ClassifiedVocalRegion] = []
    for region in sorted(regions, key=lambda item: item.start):
        if (
            merged
            and merged[-1].kind == region.kind
            and region.start - merged[-1].end
            <= (
                _MUSIC_FIRST_SPEECH_MERGE_GAP_SECONDS
                if region.kind == "speech"
                else _MUSIC_FIRST_MUSIC_MERGE_GAP_SECONDS
                if region.kind == "vocal_music"
                else _MUSIC_FIRST_ACTIVITY_GAP_SECONDS
            )
        ):
            previous = merged[-1]
            total = max(1e-9, previous.duration + region.duration)
            merged[-1] = _ClassifiedVocalRegion(
                start=previous.start,
                end=max(previous.end, region.end),
                kind=region.kind,
                confidence=(
                    previous.confidence * previous.duration
                    + region.confidence * region.duration
                )
                / total,
                speech_probability=(
                    previous.speech_probability * previous.duration
                    + region.speech_probability * region.duration
                )
                / total,
                music_probability=(
                    previous.music_probability * previous.duration
                    + region.music_probability * region.duration
                )
                / total,
                singing_probability=(
                    previous.singing_probability * previous.duration
                    + region.singing_probability * region.duration
                )
                / total,
            )
        else:
            merged.append(region)
    return merged


def _pad_classified_vocal_regions(
    regions: Sequence[_ClassifiedVocalRegion],
    *,
    padding: float,
    duration: float,
) -> list[tuple[_ClassifiedVocalRegion, float, float]]:
    """Pad each region without allowing opposite classes to overlap."""
    ordered = sorted(regions, key=lambda item: item.start)
    bounds = [
        [max(0.0, item.start - padding), min(duration, item.end + padding)]
        for item in ordered
    ]
    for index in range(len(ordered) - 1):
        left, right = ordered[index], ordered[index + 1]
        if bounds[index][1] <= bounds[index + 1][0]:
            continue
        if left.end <= right.start:
            split = (left.end + right.start) / 2.0
            bounds[index][1] = min(bounds[index][1], split)
            bounds[index + 1][0] = max(bounds[index + 1][0], split)
    return [
        (region, start, end)
        for region, (start, end) in zip(ordered, bounds, strict=True)
        if end > start
    ]
