"""Pure evidence helpers for pruning windowed speaker tracks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import remove_dc
from ..embedding import weighted_aggregate
from ..timeline import merge_intervals
from .constants import (
    _WINDOWED_GATING_ANCHOR_FRAME_MS,
    _WINDOWED_GATING_ANCHOR_HOP_MS,
    _WINDOWED_GATING_ANCHOR_MERGE_GAP_SECONDS,
    _WINDOWED_GATING_ANCHOR_MIN_SECONDS,
    _WINDOWED_GATING_DOMINANCE_DB,
    _WINDOWED_MERGE_BLOCK_SECONDS,
    _WINDOWED_MERGE_MAX_GAIN,
    _WINDOWED_MERGE_MIN_IMPROVEMENT_RATIO,
)
from .types import _SpeechCandidate


def _activity_mask(audio: np.ndarray) -> np.ndarray:
    array = np.asarray(audio, dtype=np.float32).reshape(-1)
    return np.abs(array) > 1e-7


def _exclusive_energy_ratios(
    candidates: Sequence[_SpeechCandidate],
) -> list[float]:
    """Return each candidate's energy fraction outside all other active regions."""
    if not candidates:
        return []
    length = max(len(candidate.audio) for candidate in candidates)
    arrays: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for candidate in candidates:
        array = np.zeros(length, dtype=np.float32)
        source = np.asarray(candidate.audio, dtype=np.float32).reshape(-1)
        array[: len(source)] = source
        arrays.append(array)
        masks.append(_activity_mask(array))
    ratios: list[float] = []
    for index, (array, mask) in enumerate(zip(arrays, masks)):
        total = float(np.sum(np.square(array[mask], dtype=np.float64)))
        if total <= 1e-12:
            ratios.append(0.0)
            continue
        others = np.zeros(length, dtype=bool)
        for other_index, other_mask in enumerate(masks):
            if other_index != index:
                others |= other_mask
        exclusive = mask & ~others
        energy = float(np.sum(np.square(array[exclusive], dtype=np.float64)))
        ratios.append(float(energy / total))
    return ratios


def _active_waveform_correlation(
    first: _SpeechCandidate,
    second: _SpeechCandidate,
) -> float:
    """Measure aligned waveform similarity only where both tracks are active."""
    length = min(len(first.audio), len(second.audio))
    if length == 0:
        return 0.0
    left = np.asarray(first.audio[:length], dtype=np.float64)
    right = np.asarray(second.audio[:length], dtype=np.float64)
    active = _activity_mask(left) & _activity_mask(right)
    if int(np.count_nonzero(active)) < 800:
        return 0.0
    left_active = remove_dc(left[active]).astype(np.float64)
    right_active = remove_dc(right[active]).astype(np.float64)
    denominator = float(np.linalg.norm(left_active) * np.linalg.norm(right_active))
    if denominator <= 1e-12:
        return 0.0
    return abs(float(np.dot(left_active, right_active)) / denominator)


def _clip_overlap_seconds(
    first: _SpeechCandidate,
    second: _SpeechCandidate,
) -> float:
    overlap = 0.0
    for first_start, first_end, _ in first.clips:
        for second_start, second_end, _ in second.clips:
            start = max(first_start, second_start)
            end = min(first_end, second_end)
            if end > start:
                overlap += end - start
    return overlap


def _residual_gain(
    candidate: _SpeechCandidate,
    kept: Sequence[_SpeechCandidate],
    mixture: np.ndarray | None,
) -> float | None:
    """Return how much candidate energy reduces the unexplained mixture."""
    if mixture is None:
        return None
    length = max(
        len(mixture),
        len(candidate.audio),
        *(len(item.audio) for item in kept),
    )
    residual = np.zeros(length, dtype=np.float64)
    source_mixture = np.asarray(mixture, dtype=np.float64).reshape(-1)
    residual[: len(source_mixture)] = source_mixture
    for item in kept:
        audio = np.asarray(item.audio, dtype=np.float64).reshape(-1)
        residual[: len(audio)] -= audio
    audio = np.asarray(candidate.audio, dtype=np.float64).reshape(-1)
    mask = _activity_mask(audio)
    if not np.any(mask):
        return None
    reference = residual[: len(audio)][mask]
    projected = audio[mask]
    candidate_energy = float(np.mean(np.square(projected)))
    if candidate_energy <= 1e-12:
        return None
    before = float(np.mean(np.square(reference)))
    after = float(np.mean(np.square(reference - projected)))
    return float((before - after) / candidate_energy)


def _projected_block_residual(
    residual: np.ndarray,
    audio: np.ndarray,
    *,
    maximum_gain: float,
) -> tuple[np.ndarray, float]:
    """Fit one block to the unexplained mixture and return its energy reduction."""
    length = len(residual)
    projected = np.zeros(length, dtype=np.float64)
    source = np.asarray(audio, dtype=np.float64).reshape(-1)[:length]
    projected[: len(source)] = source
    energy = float(np.dot(projected, projected))
    if energy <= 1e-12:
        return projected.astype(np.float32), 0.0
    gain = float(np.clip(np.dot(residual, projected) / energy, 0.0, maximum_gain))
    scaled = projected * gain
    reduction = float(2.0 * gain * np.dot(residual, projected) - gain * gain * energy)
    return scaled.astype(np.float32), max(0.0, reduction)


def _merge_complementary_same_speaker(
    existing: _SpeechCandidate,
    candidate: _SpeechCandidate,
    others: Sequence[_SpeechCandidate],
    mixture: np.ndarray | None,
    sample_rate: int,
) -> tuple[_SpeechCandidate, float]:
    """Merge a same-speaker window view region by region into ``existing``.

    The second return value is the duration where the candidate explains
    materially more of the mixture residual than the existing track. It lets
    callers distinguish a complementary view from an exact duplicate or a weak
    mixed residual.
    """
    if mixture is None:
        return existing, 0.0
    block = max(1, round(_WINDOWED_MERGE_BLOCK_SECONDS * sample_rate))
    length = max(
        len(mixture),
        len(existing.audio),
        len(candidate.audio),
        *(len(item.audio) for item in others),
    )
    residual = np.zeros(length, dtype=np.float64)
    mixture_array = np.asarray(mixture, dtype=np.float64).reshape(-1)
    residual[: len(mixture_array)] = mixture_array
    for item in others:
        other = np.asarray(item.audio, dtype=np.float64).reshape(-1)
        residual[: len(other)] -= other

    merged_audio = np.zeros(length, dtype=np.float32)
    advantage_samples = 0
    for start in range(0, length, block):
        end = min(length, start + block)
        reference = residual[start:end]
        reference_energy = float(np.dot(reference, reference))
        existing_block, existing_reduction = _projected_block_residual(
            reference,
            existing.audio[start:end],
            maximum_gain=_WINDOWED_MERGE_MAX_GAIN,
        )
        candidate_block, candidate_reduction = _projected_block_residual(
            reference,
            candidate.audio[start:end],
            maximum_gain=_WINDOWED_MERGE_MAX_GAIN,
        )
        if candidate_reduction > existing_reduction:
            merged_audio[start:end] = candidate_block
        else:
            merged_audio[start:end] = existing_block
        if (
            reference_energy > 1e-12
            and candidate_reduction - existing_reduction
            >= _WINDOWED_MERGE_MIN_IMPROVEMENT_RATIO * reference_energy
        ):
            advantage_samples += end - start

    intervals = merge_intervals(
        [(start, end) for start, end, _ in (*existing.clips, *candidate.clips)],
        max_gap_seconds=0.10,
    )
    confidence = max(existing.confidence, candidate.confidence)
    identity_scores = [
        value
        for value in (existing.identity_score, candidate.identity_score)
        if value is not None
    ]
    merged = _SpeechCandidate(
        audio=merged_audio,
        clips=tuple((start, end, confidence) for start, end in intervals),
        embedding=weighted_aggregate(
            [existing.embedding, candidate.embedding],
            [max(existing.duration, 0.01), max(candidate.duration, 0.01)],
        ),
        confidence=confidence,
        origins=tuple(dict.fromkeys((*existing.origins, *candidate.origins))),
        speaker_id=existing.speaker_id or candidate.speaker_id,
        display_name=existing.display_name or candidate.display_name,
        identity_score=max(identity_scores) if identity_scores else None,
        identity_ambiguous=(
            existing.identity_ambiguous or candidate.identity_ambiguous
        ),
        cluster_id=(
            existing.cluster_id
            if existing.cluster_id is not None
            else candidate.cluster_id
        ),
        cluster_similarity=max(
            [
                value
                for value in (
                    existing.cluster_similarity,
                    candidate.cluster_similarity,
                )
                if value is not None
            ],
            default=None,
        ),
        competitor_similarity=max(
            [
                value
                for value in (
                    existing.competitor_similarity,
                    candidate.competitor_similarity,
                )
                if value is not None
            ],
            default=None,
        ),
        crosstalk_gated_seconds=(
            existing.crosstalk_gated_seconds + candidate.crosstalk_gated_seconds
        ),
    )
    return merged, advantage_samples / sample_rate


def _window_candidate_quality(
    candidate: _SpeechCandidate,
    exclusive_energy_ratio: float,
) -> tuple[float, float, float, float]:
    silhouette = candidate.cluster_silhouette
    return (
        (candidate.window_evidence or 0.0)
        + exclusive_energy_ratio
        + max(0.0, silhouette if silhouette is not None else 0.0),
        exclusive_energy_ratio,
        candidate.confidence,
        candidate.duration,
    )


def _frame_energies(
    candidates: Sequence[_SpeechCandidate],
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return per-stem frame variance, frame starts, and frame size."""
    length = max((len(candidate.audio) for candidate in candidates), default=0)
    if length == 0:
        return (
            np.zeros((len(candidates), 0), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            0,
        )
    frame_samples = min(
        length,
        max(1, round(_WINDOWED_GATING_ANCHOR_FRAME_MS * sample_rate / 1000.0)),
    )
    hop_samples = max(1, round(_WINDOWED_GATING_ANCHOR_HOP_MS * sample_rate / 1000.0))
    starts = list(range(0, max(1, length - frame_samples + 1), hop_samples))
    last_start = length - frame_samples
    if starts[-1] != last_start:
        starts.append(last_start)
    starts_array = np.asarray(starts, dtype=np.int64)
    energies = np.zeros((len(candidates), len(starts)), dtype=np.float64)
    for row, candidate in enumerate(candidates):
        audio = np.zeros(length, dtype=np.float64)
        source = np.asarray(candidate.audio, dtype=np.float64).reshape(-1)
        audio[: len(source)] = remove_dc(source)
        cumulative = np.concatenate(([0.0], np.cumsum(audio)))
        cumulative_square = np.concatenate(([0.0], np.cumsum(np.square(audio))))
        sums = cumulative[starts_array + frame_samples] - cumulative[starts_array]
        squared = (
            cumulative_square[starts_array + frame_samples]
            - cumulative_square[starts_array]
        )
        energies[row] = np.maximum(
            0.0,
            squared / float(frame_samples) - np.square(sums / float(frame_samples)),
        )
    return energies, starts_array, frame_samples


def _dominance_intervals(
    energies: np.ndarray,
    starts: np.ndarray,
    frame_samples: int,
    sample_rate: int,
    candidate_index: int,
) -> tuple[tuple[float, float], ...]:
    row = energies[candidate_index]
    others = np.delete(energies, candidate_index, axis=0)
    rival_max = np.max(others, axis=0) if len(others) else np.zeros_like(row)
    dominance_factor = 10.0 ** (_WINDOWED_GATING_DOMINANCE_DB / 10.0)
    active = (row > 1e-12) & (
        (rival_max <= 1e-12) | (row >= rival_max * dominance_factor)
    )
    indices = np.flatnonzero(active)
    if len(indices) == 0:
        return ()
    frame_intervals: list[tuple[float, float]] = []
    run_start = int(indices[0])
    previous = run_start
    for raw_index in indices[1:]:
        index = int(raw_index)
        if index != previous + 1:
            frame_intervals.append(
                (
                    float(starts[run_start]) / sample_rate,
                    float(starts[previous] + frame_samples) / sample_rate,
                )
            )
            run_start = index
        previous = index
    frame_intervals.append(
        (
            float(starts[run_start]) / sample_rate,
            float(starts[previous] + frame_samples) / sample_rate,
        )
    )
    return tuple(
        merge_intervals(
            frame_intervals,
            max_gap_seconds=_WINDOWED_GATING_ANCHOR_MERGE_GAP_SECONDS,
            min_duration_seconds=_WINDOWED_GATING_ANCHOR_MIN_SECONDS,
        )
    )
