"""Raw frame relabeling and diarization segment reconstruction."""

from __future__ import annotations

import numpy as np

from ..diarization_types import DiarizationSegment
from .state import _AdaptiveState
from .types import _EmbeddedSlot, _round_half_up


class _AdaptiveTimelineMixin(_AdaptiveState):
    def _finalize_raw_labels(
        self,
        raw_labels: np.ndarray,
        cluster_by_slot: dict[tuple[int, int], int],
        num_clusters: int,
        sample_count: int,
    ) -> np.ndarray:
        chunk_count, frame_count, _ = raw_labels.shape
        num_frames = (
            self.window_size + (chunk_count - 1) * self.window_shift
        ) // self.receptive_field_shift + 1
        counts = np.zeros((num_frames, num_clusters), dtype=np.int32)
        speaker_count_sum = np.zeros(num_frames, dtype=np.float64)
        weight = np.zeros(num_frames, dtype=np.float64)
        for chunk_index, labels in enumerate(raw_labels):
            relabeled = np.zeros((frame_count, num_clusters), dtype=np.uint8)
            for slot in range(self.local_speaker_slots):
                cluster = cluster_by_slot.get((chunk_index, slot))
                if cluster is None:
                    continue
                relabeled[labels[:, slot] > 0, cluster] = 1
            start = _round_half_up(
                chunk_index * self.window_shift / self.receptive_field_shift
            )
            counts[start : start + frame_count] += relabeled
            speaker_count_sum[start : start + frame_count] += labels.sum(axis=1)
            weight[start : start + frame_count] += 1
        has_last_chunk = (
            sample_count > self.window_size
            and (sample_count - self.window_size) % self.window_shift > 0
        )
        if has_last_chunk:
            last_frame = min(sample_count // self.receptive_field_shift, num_frames - 1)
            counts = counts[: last_frame + 1]
            speaker_count_sum = speaker_count_sum[: last_frame + 1]
            weight = weight[: last_frame + 1]
        speakers_per_frame = (speaker_count_sum / (weight + 1e-12) + 0.5).astype(
            np.int32
        )
        final_labels = np.zeros(counts.shape, dtype=bool)
        for frame_index in range(len(counts)):
            requested = min(int(speakers_per_frame[frame_index]), num_clusters)
            if requested <= 0:
                continue
            top = np.argsort(-counts[frame_index], kind="stable")[:requested]
            selected = top[counts[frame_index, top] > 0]
            final_labels[frame_index, selected] = True
        return final_labels

    def _segments_from_labels(
        self,
        final_labels: np.ndarray,
        embedded: list[_EmbeddedSlot],
        assignments: np.ndarray,
        silhouettes: np.ndarray,
    ) -> tuple[tuple[DiarizationSegment, ...], tuple[int, ...]]:
        interval_buckets: dict[int, list[tuple[int, int, float]]] = {}
        for item, cluster, silhouette in zip(
            embedded, assignments.tolist(), silhouettes.tolist()
        ):
            if silhouette < -2.0 and final_labels.shape[1] > 1:
                continue
            bucket = interval_buckets.setdefault(int(cluster), [])
            for start, end in item.slot.spans:
                bucket.append((start, end, max(float(silhouette), -2.0)))

        scale = self.receptive_field_shift / float(self.sample_rate)
        offset = 0.5 * self.receptive_field_size / float(self.sample_rate)
        frame_count, cluster_count = final_labels.shape
        labelled_segments: list[tuple[DiarizationSegment, int]] = []
        for cluster in range(cluster_count):
            active = bool(final_labels[0, cluster])
            start_index = 0 if active else -1
            raw_segments: list[tuple[float, float]] = []
            for frame_index in range(1, frame_count):
                if active and not final_labels[frame_index, cluster]:
                    raw_segments.append(
                        (
                            start_index * scale + offset,
                            frame_index * scale + offset,
                        )
                    )
                    active = False
                elif not active and final_labels[frame_index, cluster]:
                    active = True
                    start_index = frame_index
            if active:
                raw_segments.append(
                    ((start_index * scale) + offset, (frame_count - 1) * scale + offset)
                )
            merged: list[list[float]] = []
            for segment_start_time, segment_end_time in raw_segments:
                if (
                    merged
                    and segment_start_time - merged[-1][1] < self.min_duration_off
                ):
                    merged[-1][1] = segment_end_time
                else:
                    merged.append([segment_start_time, segment_end_time])
            bucket = interval_buckets.get(cluster, [])
            for segment_start_time, segment_end_time in merged:
                if segment_end_time - segment_start_time <= self.min_duration_on:
                    continue
                segment_start = int(segment_start_time * self.sample_rate)
                segment_end = int(segment_end_time * self.sample_rate)
                overlapping = [
                    value
                    for interval_start, interval_end, value in bucket
                    if interval_end > segment_start and interval_start < segment_end
                ]
                confidence = float(np.mean(overlapping)) if overlapping else -2.0
                labelled_segments.append(
                    (
                        DiarizationSegment(
                            start=float(segment_start_time),
                            end=float(segment_end_time),
                            speaker=cluster,
                            confidence=confidence,
                        ),
                        cluster,
                    )
                )
        if not labelled_segments:
            return (), ()
        first_start: dict[int, float] = {}
        for segment, _ in labelled_segments:
            first_start[segment.speaker] = min(
                first_start.get(segment.speaker, segment.start), segment.start
            )
        order = sorted(first_start, key=first_start.__getitem__)
        remap = {old: new for new, old in enumerate(order)}
        segments = tuple(
            sorted(
                (
                    DiarizationSegment(
                        start=segment.start,
                        end=segment.end,
                        speaker=remap[segment.speaker],
                        confidence=segment.confidence,
                    )
                    for segment, _ in labelled_segments
                ),
                key=lambda item: (item.start, item.end, item.speaker),
            )
        )
        return segments, tuple(order)
