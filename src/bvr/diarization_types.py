"""Shared diarization data structures and interval post-processing."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiarizationSegment:
    start: float
    end: float
    speaker: int
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class DiarizationResult:
    segments: tuple[DiarizationSegment, ...]
    num_speakers: int
    cluster_centroids: tuple[np.ndarray, ...] = ()
    clustering: dict[str, object] | None = None
    reliable_segments: tuple[DiarizationSegment, ...] = ()
    raw_segments: tuple[DiarizationSegment, ...] = ()

    def by_speaker(self) -> dict[int, tuple[DiarizationSegment, ...]]:
        grouped: dict[int, list[DiarizationSegment]] = {}
        for segment in self.segments:
            grouped.setdefault(segment.speaker, []).append(segment)
        return {speaker: tuple(rows) for speaker, rows in grouped.items()}


def pad_diarization_segments(
    segments: Sequence[DiarizationSegment],
    padding_seconds: float,
    *,
    duration_seconds: float | None = None,
) -> tuple[DiarizationSegment, ...]:
    """Expand speaker boundaries into adjacent unoccupied time, then merge.

    Expansion never crosses an interval occupied by another original segment.
    When two speakers face the same short gap, each may extend into it by up to
    ``padding_seconds``, so overlap remains possible. Original overlap is kept.
    """
    if padding_seconds < 0:
        raise ValueError("boundary padding must not be negative")
    if duration_seconds is not None and duration_seconds < 0:
        raise ValueError("duration_seconds must not be negative")
    if not segments or padding_seconds == 0:
        return tuple(
            sorted(segments, key=lambda item: (item.start, item.end, item.speaker))
        )

    original = sorted(segments, key=lambda item: (item.start, item.end, item.speaker))
    union: list[tuple[float, float]] = []
    for segment in original:
        if union and segment.start <= union[-1][1] + 1e-9:
            union[-1] = (union[-1][0], max(union[-1][1], segment.end))
        else:
            union.append((segment.start, segment.end))
    starts = [item[0] for item in union]
    ends = [item[1] for item in union]

    expanded: list[DiarizationSegment] = []
    for segment in original:
        start = segment.start
        end = segment.end
        left_index = bisect_right(starts, start) - 1
        if left_index >= 0 and abs(start - starts[left_index]) <= 1e-9:
            previous_end = ends[left_index - 1] if left_index > 0 else 0.0
            gap = max(0.0, start - previous_end)
            start = max(0.0, start - min(padding_seconds, gap))
        right_index = bisect_left(ends, end)
        if right_index < len(ends) and abs(end - ends[right_index]) <= 1e-9:
            next_start = (
                starts[right_index + 1]
                if right_index + 1 < len(starts)
                else end + padding_seconds
            )
            gap = max(0.0, next_start - end)
            end = end + min(padding_seconds, gap)
            if duration_seconds is not None:
                end = min(end, max(segment.end, duration_seconds))
        expanded.append(
            DiarizationSegment(
                start=round(start, 6),
                end=round(end, 6),
                speaker=segment.speaker,
                confidence=segment.confidence,
            )
        )

    merged: list[DiarizationSegment] = []
    for segment in sorted(
        expanded, key=lambda item: (item.speaker, item.start, item.end)
    ):
        if (
            merged
            and merged[-1].speaker == segment.speaker
            and segment.start <= merged[-1].end + 1e-9
        ):
            previous = merged[-1]
            merged[-1] = DiarizationSegment(
                start=previous.start,
                end=max(previous.end, segment.end),
                speaker=previous.speaker,
                confidence=min(previous.confidence, segment.confidence),
            )
        else:
            merged.append(segment)
    return tuple(
        sorted(merged, key=lambda item: (item.start, item.end, item.speaker))
    )
