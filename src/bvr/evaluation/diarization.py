"""RTTM/timeline conversion and diarization metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import DiarizationMetrics, DiarizationTurn


def parse_rttm(path: Path | str) -> list[DiarizationTurn]:
    turns = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        parts = raw.split()
        if len(parts) < 8 or parts[0].upper() != "SPEAKER":
            continue
        start = float(parts[3])
        duration = float(parts[4])
        speaker = parts[7]
        if duration > 0:
            turns.append(
                DiarizationTurn(start=start, end=start + duration, speaker=speaker)
            )
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker))


def timeline_to_turns(project: dict[str, Any]) -> list[DiarizationTurn]:
    turns = []
    for track in project.get("tracks", []):
        if track.get("kind") != "speech":
            continue
        speaker = str(track.get("track_id"))
        for clip in track.get("clips", []):
            start = float(clip["start_ms"]) / 1000.0
            end = float(clip["end_ms"]) / 1000.0
            if end > start:
                turns.append(DiarizationTurn(start=start, end=end, speaker=speaker))
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker))


def diarization_metrics(
    reference: Sequence[DiarizationTurn],
    hypothesis: Sequence[DiarizationTurn],
    *,
    step: float = 0.01,
    collar: float = 0.0,
    ignore_overlap: bool = False,
    ignored_intervals: Sequence[tuple[float, float]] = (),
) -> DiarizationMetrics:
    """Score frame centers; ``collar`` is the excluded radius around each boundary.

    JER averages over reference speakers active on scored frames. With no scored
    reference speaker, JER is 1 for scored system speech and 0 otherwise.
    Speaker counts describe the inputs before exclusions. ``track_purity``
    averages each output track's best single-reference overlap, while
    ``track_completeness`` averages each reference speaker's best single-track
    overlap; together they expose merged and split anonymous speakers.
    """
    if step <= 0 or collar < 0:
        raise ValueError("step 必须为正数，collar 不能为负")
    raw_ignored = [
        (max(0.0, float(start)), float(end)) for start, end in ignored_intervals
    ]
    if any(end < start for start, end in raw_ignored):
        raise ValueError("ignored_intervals 不能包含负区间")
    ignored = [(start, end) for start, end in raw_ignored if end > start]
    max_end = max(
        [0.0] + [turn.end for turn in reference] + [turn.end for turn in hypothesis]
    )
    if max_end <= 0:
        return DiarizationMetrics(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            collar,
            step,
            speaker_count_error=0,
            speaker_count_exact=True,
            track_purity=1.0,
            track_completeness=1.0,
        )
    frame_count = math.ceil(max_end / step)
    centers = (np.arange(frame_count, dtype=np.float64) + 0.5) * step

    def times(turns: Sequence[DiarizationTurn]) -> np.ndarray:
        endpoints = [(turn.start, turn.end) for turn in turns]
        return np.asarray(endpoints, dtype=np.float64).reshape(-1, 2)

    ref_times = times(reference)
    ref_bounds = centers.searchsorted(ref_times)
    hyp_bounds = centers.searchsorted(times(hypothesis))
    collar_times = ref_times.ravel() if collar > 0 else np.empty(0)
    collar_starts = centers.searchsorted(collar_times - collar)
    collar_ends = centers.searchsorted(collar_times + collar, side="right")
    ignored_times: np.ndarray = (
        np.asarray(ignored, dtype=np.float64).reshape(-1, 2)
        if ignored
        else np.empty((0, 2), dtype=np.float64)
    )
    ignored_bounds = centers.searchsorted(ignored_times)
    edges = np.unique(
        np.concatenate(
            (
                [0, frame_count],
                ref_bounds.ravel(),
                hyp_bounds.ravel(),
                collar_starts,
                collar_ends,
                ignored_bounds.ravel(),
            )
        )
    )
    weights = np.diff(edges)

    def activity(turns: Sequence[DiarizationTurn], bounds: np.ndarray) -> np.ndarray:
        speakers = sorted({turn.speaker for turn in turns})
        indices = {speaker: index for index, speaker in enumerate(speakers)}
        active = np.zeros((len(speakers), weights.size), dtype=bool)
        for turn, (start, end) in zip(turns, edges.searchsorted(bounds)):
            active[indices[turn.speaker], start:end] = True
        return active

    ref_active = activity(reference, ref_bounds)
    hyp_active = activity(hypothesis, hyp_bounds)
    ref_count = ref_active.sum(axis=0)
    hyp_count = hyp_active.sum(axis=0)
    collar_ranges = zip(
        edges.searchsorted(collar_starts), edges.searchsorted(collar_ends)
    )
    for start, end in collar_ranges:
        weights[start:end] = 0
    ignored_ranges = zip(
        edges.searchsorted(ignored_bounds[:, 0]),
        edges.searchsorted(ignored_bounds[:, 1]),
    )
    for start, end in ignored_ranges:
        weights[start:end] = 0
    if ignore_overlap:
        weights[ref_count > 1] = 0

    ref_weighted = ref_active * weights
    overlap = ref_weighted @ hyp_active.T
    ref_durations = ref_weighted.sum(axis=1)
    hyp_durations = hyp_active @ weights
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    matched_units = overlap[rows, cols].sum()
    missed_units = np.maximum(ref_count - hyp_count, 0) @ weights
    false_alarm_units = np.maximum(hyp_count - ref_count, 0) @ weights
    confusion_units = np.minimum(ref_count, hyp_count) @ weights - matched_units
    denominator = max(1, int(ref_durations.sum()))
    der = (missed_units + false_alarm_units + confusion_units) / denominator
    miss_rate = missed_units / denominator
    false_alarm_rate = false_alarm_units / denominator
    confusion_rate = confusion_units / denominator

    scored_refs = ref_durations > 0
    if scored_refs.any():
        intersection = overlap[scored_refs]
        union = ref_durations[scored_refs, None] + hyp_durations - intersection
        jaccard = intersection / union
        rows, cols = linear_sum_assignment(jaccard, maximize=True)
        jer = 1.0 - jaccard[rows, cols].sum() / np.count_nonzero(scored_refs)
    else:
        jer = float(hyp_durations.any())

    reference_count = ref_active.shape[0]
    hypothesis_count = hyp_active.shape[0]
    speaker_count_error = abs(reference_count - hypothesis_count)
    speaker_count_exact = speaker_count_error == 0
    active_reference = ref_durations > 0
    active_hypothesis = hyp_durations > 0
    if active_reference.any() and active_hypothesis.any():
        track_purity = float(
            np.mean(
                [
                    float(np.max(overlap[:, index])) / hyp_durations[index]
                    for index in np.flatnonzero(active_hypothesis)
                ]
            )
        )
        track_completeness = float(
            np.mean(
                [
                    float(np.max(overlap[index, :])) / ref_durations[index]
                    for index in np.flatnonzero(active_reference)
                ]
            )
        )
    elif not active_reference.any() and not active_hypothesis.any():
        track_purity = 1.0
        track_completeness = 1.0
    else:
        track_purity = 0.0
        track_completeness = 0.0

    return DiarizationMetrics(
        der=float(der),
        jer=float(jer),
        miss_rate=float(miss_rate),
        false_alarm_rate=float(false_alarm_rate),
        confusion_rate=float(confusion_rate),
        reference_speaker_count=reference_count,
        hypothesis_speaker_count=hypothesis_count,
        collar=float(collar),
        step=float(step),
        speaker_count_error=speaker_count_error,
        speaker_count_exact=speaker_count_exact,
        track_purity=track_purity,
        track_completeness=track_completeness,
    )
