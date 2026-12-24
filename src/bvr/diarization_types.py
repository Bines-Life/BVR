"""共享的 diarization 数据结构与区间后处理喵。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiarizationSegment:
    """一个说话人片段，时间为秒，``speaker`` 是聚类后的说话人编号喵。"""

    start: float
    end: float
    speaker: int
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        """片段时长（秒），等于 ``end - start``。"""
        return self.end - self.start


@dataclass(frozen=True)
class DiarizationResult:
    """一次 diarization 的完整结果喵。

    ``segments`` 是最终片段；``raw_segments`` 和 ``reliable_segments`` 保留中间
    版本，``cluster_centroids`` 与 ``clustering`` 给诊断用，可能为空。
    """

    segments: tuple[DiarizationSegment, ...]
    num_speakers: int
    cluster_centroids: tuple[np.ndarray, ...] = ()
    clustering: dict[str, object] | None = None
    reliable_segments: tuple[DiarizationSegment, ...] = ()
    raw_segments: tuple[DiarizationSegment, ...] = ()

    def by_speaker(self) -> dict[int, tuple[DiarizationSegment, ...]]:
        """按说话人编号分组，返回 ``{speaker: (片段, ...)}`` 的字典喵。"""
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
    """把说话人边界向相邻的空闲时间段外扩，再合并同人相接的片段喵。

    外扩永远不会越过其他原始片段占据的区间。两个说话人隔着同一个短空隙时，
    各自最多都能往空隙里扩 ``padding_seconds``，所以扩完仍可能重叠；原本就
    重叠的部分保持不动。返回结果按 ``(start, end, speaker)`` 排序。
    """
    if padding_seconds < 0:
        raise ValueError("boundary padding must not be negative")
    if duration_seconds is not None and duration_seconds < 0:
        raise ValueError("duration_seconds must not be negative")
    if not segments or padding_seconds == 0:
        return tuple(
            sorted(segments, key=lambda item: (item.start, item.end, item.speaker))
        )

    # 先按时间和说话人排序，方便后面合并出「被占据区间」的并集。
    original = sorted(segments, key=lambda item: (item.start, item.end, item.speaker))
    union: list[tuple[float, float]] = []
    for segment in original:
        # 1e-9 是浮点容差：首尾相接的片段视作连续占据，不让边界从缝里穿过去。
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
        # 往左扩：只有当本片段是所在占据块的起点时才有空隙可扩。
        left_index = bisect_right(starts, start) - 1
        if left_index >= 0 and abs(start - starts[left_index]) <= 1e-9:
            previous_end = ends[left_index - 1] if left_index > 0 else 0.0
            gap = max(0.0, start - previous_end)
            start = max(0.0, start - min(padding_seconds, gap))
        # 往右扩：同理只认占据块的终点，扩到下一个块的起点或时长上限为止。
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

    # 按说话人聚合，同一人重叠或相接（容差 1e-9）的片段合并成一条。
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
                # 合并后的置信度取较小值，保守一点总没错。
                confidence=min(previous.confidence, segment.confidence),
            )
        else:
            merged.append(segment)
    return tuple(sorted(merged, key=lambda item: (item.start, item.end, item.speaker)))
