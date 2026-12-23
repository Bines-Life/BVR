"""Turn splitting and masking helpers for the music-first route."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from ..audio import rms_dbfs
from ..config import EngineConfig
from ..embedding import (
    SpeakerEmbedder,
    extract_windows,
    l2_normalize,
    weighted_aggregate,
)
from ..errors import BvrError
from ..separation import DiarizationSegment
from .audio_ops import _fade_regions
from .constants import (
    _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
    _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
    _MUSIC_FIRST_SPLIT_MAX_CANDIDATES,
    _MUSIC_FIRST_SPLIT_MIN_PROMINENCE_DB,
    _MUSIC_FIRST_SPLIT_MIN_REGION_SECONDS,
    _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS,
    _MUSIC_FIRST_SPLIT_MIN_VALLEY_SEPARATION_SECONDS,
    _MUSIC_FIRST_SPLIT_VALLEY_HOP_SECONDS,
    _MUSIC_FIRST_SPLIT_VALLEY_WINDOW_SECONDS,
)
from .types import _ClassifiedVocalRegion


def _similarity_speaker_groups(
    embeddings: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    similarity_threshold: float,
    max_speakers: int,
    target_speakers: int,
) -> list[list[int]]:
    """Average-linkage groups with an explicit similarity floor.

    The target count only caps a naturally over-split partition. It never
    fabricates another speaker when fewer distinct turns are present.
    """
    if not embeddings or len(embeddings) != len(weights):
        return []
    normalized = [l2_normalize(item) for item in embeddings]
    members = [[index] for index in range(len(normalized))]
    centroids = [item.astype(np.float64) for item in normalized]
    totals = [max(1e-6, float(item)) for item in weights]
    while len(members) > 1:
        best_pair: tuple[int, int] | None = None
        best_similarity = -2.0
        for left in range(len(members)):
            for right in range(left + 1, len(members)):
                similarity = float(np.dot(centroids[left], centroids[right]))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_pair = (left, right)
        must_merge = (
            best_similarity >= similarity_threshold
            or len(members) > max_speakers
            or (target_speakers > 0 and len(members) > target_speakers)
        )
        if best_pair is None or not must_merge:
            break
        left, right = best_pair
        combined = centroids[left] * totals[left] + centroids[right] * totals[right]
        totals[left] += totals[right]
        centroids[left] = combined / max(1e-12, float(np.linalg.norm(combined)))
        members[left].extend(members[right])
        del members[right]
        del centroids[right]
        del totals[right]
    return sorted(
        (sorted(group) for group in members),
        key=lambda group: group[0],
    )


def _has_speaker_overlap(
    segments: Sequence[DiarizationSegment], minimum_overlap: float
) -> bool:
    ordered = sorted(segments, key=lambda item: item.start)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if right.start >= left.end:
                break
            if left.speaker == right.speaker:
                continue
            if (
                min(left.end, right.end) - max(left.start, right.start)
                >= minimum_overlap
            ):
                return True
    return False


def _signal_residual_ratio(source: np.ndarray, extracted: np.ndarray) -> float:
    """Return the unextracted fraction relative to an expected speech signal."""
    expected = np.asarray(source, dtype=np.float64)
    actual = np.asarray(extracted, dtype=np.float64)
    if expected.shape != actual.shape:
        return 1.0
    denominator = float(np.linalg.norm(expected))
    if denominator <= 1e-12:
        return 0.0
    return float(np.linalg.norm(expected - actual) / denominator)


def _mask_music_first_turn(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    sample_rate: int,
    *,
    active_start: float,
    active_end: float,
    start: float,
    end: float,
    fade_ms: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mask one speech turn after removing its projection on accompaniment.

    Spleeter occasionally leaves a small amount of the music bed in its vocal
    stem.  Projecting that component out changes the turn RMS by well under a
    tenth of a decibel on ordinary speech, while removing correlated music
    from the rendered speech track.  The compensation is bounded and skipped
    when accompaniment itself is negligible or implausibly dominant.
    """
    first = max(0, min(len(vocals), round(start * sample_rate)))
    last = max(first, min(len(vocals), round(end * sample_rate)))
    if last <= first:
        empty = np.zeros(len(vocals), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.float32), 0.0
    active_first = max(first, min(last, round(active_start * sample_rate)))
    active_last = max(active_first, min(last, round(active_end * sample_rate)))
    alpha = 0.0
    if active_last > active_first:
        active_vocals = vocals[active_first:active_last].astype(np.float64)
        active_music = accompaniment[active_first:active_last].astype(np.float64)
        denominator = float(np.dot(active_music, active_music))
        music_level = rms_dbfs(accompaniment[active_first:active_last])
        if denominator > 1e-12 and music_level is not None and music_level >= -55.0:
            candidate_alpha = float(np.dot(active_vocals, active_music) / denominator)
            if np.isfinite(candidate_alpha) and abs(candidate_alpha) <= 0.25:
                alpha = candidate_alpha
    cleaned = np.zeros_like(vocals, dtype=np.float32)
    if alpha == 0.0:
        cleaned[first:last] = vocals[first:last]
    else:
        cleaned[first:last] = (
            vocals[first:last].astype(np.float64)
            - alpha * accompaniment[first:last].astype(np.float64)
        ).astype(np.float32)
    masked = _fade_regions(cleaned, sample_rate, [(start, end)], fade_ms=fade_ms)
    return masked, masked[first:last], alpha


def _clean_music_first_segment(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    first: int,
    last: int,
) -> np.ndarray:
    """Project one short segment away from locally correlated accompaniment."""
    vocal_slice = np.asarray(vocals[first:last], dtype=np.float64)
    music_slice = np.asarray(accompaniment[first:last], dtype=np.float64)
    denominator = float(np.dot(music_slice, music_slice))
    if denominator <= 1e-12 or len(vocal_slice) == 0:
        return vocal_slice.astype(np.float32)
    alpha = float(np.dot(vocal_slice, music_slice) / denominator)
    alpha = float(np.clip(alpha, -0.25, 0.25))
    return (vocal_slice - alpha * music_slice).astype(np.float32)


def _split_music_first_speech_regions(
    regions: Sequence[tuple[_ClassifiedVocalRegion, float, float]],
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    embedder: SpeakerEmbedder,
    engine_config: EngineConfig,
    sample_rate: int,
    *,
    similarity_threshold: float,
) -> list[tuple[_ClassifiedVocalRegion, float, float]]:
    """Recover speaker changes bridged by residual music in a long speech run.

    Energy valleys propose candidate boundaries. A boundary is accepted only
    when embeddings measured before and after it are below the speaker
    similarity threshold, so ordinary pauses within one speaker are retained.
    """
    result: list[tuple[_ClassifiedVocalRegion, float, float]] = []
    window_samples = max(
        1,
        round(_MUSIC_FIRST_SPLIT_VALLEY_WINDOW_SECONDS * sample_rate),
    )
    hop_samples = max(
        1,
        round(_MUSIC_FIRST_SPLIT_VALLEY_HOP_SECONDS * sample_rate),
    )
    for region, start, end in regions:
        duration = end - start
        if duration < max(
            _MUSIC_FIRST_SPLIT_MIN_REGION_SECONDS,
            _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS * 2.0,
        ):
            result.append((region, start, end))
            continue
        region_first = max(0, min(len(vocals), round(start * sample_rate)))
        region_last = max(
            region_first,
            min(len(vocals), round(end * sample_rate)),
        )
        if region_last - region_first < window_samples:
            result.append((region, start, end))
            continue
        centers: list[float] = []
        levels: list[float] = []
        for offset in range(
            region_first,
            region_last - window_samples + 1,
            hop_samples,
        ):
            cleaned = _clean_music_first_segment(
                vocals,
                accompaniment,
                offset,
                offset + window_samples,
            )
            mean_square = float(np.mean(cleaned.astype(np.float64) ** 2))
            levels.append(10.0 * np.log10(max(mean_square, 1e-24)))
            centers.append((offset + window_samples / 2.0) / sample_rate)
        if len(levels) < 3:
            result.append((region, start, end))
            continue
        level_array = np.asarray(levels, dtype=np.float64)
        minimum_distance = max(
            1,
            round(
                _MUSIC_FIRST_SPLIT_MIN_VALLEY_SEPARATION_SECONDS
                / (hop_samples / sample_rate)
            ),
        )
        peak_indices, _ = find_peaks(
            -level_array,
            distance=minimum_distance,
            prominence=_MUSIC_FIRST_SPLIT_MIN_PROMINENCE_DB,
        )
        candidates = sorted(
            (
                (float(level_array[index]), float(centers[index]))
                for index in peak_indices
                if centers[index] - start >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
                and end - centers[index] >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
            ),
            key=lambda item: item[0],
        )[:_MUSIC_FIRST_SPLIT_MAX_CANDIDATES]
        accepted: list[tuple[float, float]] = []
        for _, center in candidates:
            left_end = max(
                start,
                center - _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
            )
            left_start = max(
                start,
                left_end - _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
            )
            right_start = min(
                end,
                center + _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
            )
            right_end = min(
                end,
                right_start + _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
            )
            if left_end <= left_start or right_end <= right_start:
                continue
            left_audio = _clean_music_first_segment(
                vocals,
                accompaniment,
                round(left_start * sample_rate),
                round(left_end * sample_rate),
            )
            right_audio = _clean_music_first_segment(
                vocals,
                accompaniment,
                round(right_start * sample_rate),
                round(right_end * sample_rate),
            )
            try:
                left_windows = extract_windows(
                    embedder,
                    left_audio,
                    engine_config,
                )
                right_windows = extract_windows(
                    embedder,
                    right_audio,
                    engine_config,
                )
                if not left_windows or not right_windows:
                    continue
                left_embedding = l2_normalize(
                    weighted_aggregate(
                        [item.embedding for item in left_windows],
                        [item.weight for item in left_windows],
                    )
                )
                right_embedding = l2_normalize(
                    weighted_aggregate(
                        [item.embedding for item in right_windows],
                        [item.weight for item in right_windows],
                    )
                )
                similarity = float(np.dot(left_embedding, right_embedding))
            except (BvrError, OSError, RuntimeError, ValueError):
                continue
            if similarity < similarity_threshold:
                accepted.append((similarity, center))
        boundaries: list[float] = [start]
        for _, center in sorted(accepted):
            if (
                all(
                    abs(center - existing) >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
                    for existing in boundaries
                )
                and end - center >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
            ):
                boundaries.append(center)
        boundaries.append(end)
        boundaries.sort()
        for left, right in pairwise(boundaries):
            result.append(
                (
                    replace(region, start=left, end=right),
                    left,
                    right,
                )
            )
    return result
