"""原始帧标签重映射与说话人日志分段重建喵。"""

from __future__ import annotations

import numpy as np

from ..diarization_types import DiarizationSegment
from .state import _AdaptiveState
from .types import _EmbeddedSlot, _round_half_up


class _AdaptiveTimelineMixin(_AdaptiveState):
    """把 chunk 级标签投票合并成全局时间轴，再切成分段的混入类喵。"""

    def _finalize_raw_labels(
        self,
        raw_labels: np.ndarray,
        cluster_by_slot: dict[tuple[int, int], int],
        num_clusters: int,
        sample_count: int,
    ) -> np.ndarray:
        """把每个 chunk 的局部 slot 标签映射到 cluster 并跨窗口叠加，返回 `(frames, clusters)` 布尔标签。

        每帧按平均活跃说话人数决定保留几个 cluster，再取计票最高的前几名。
        """
        chunk_count, frame_count, _ = raw_labels.shape
        # 全局帧数由最后一个窗口的起点加一个窗口长度推出，再除以帧移。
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
                # 该 slot 没分配 cluster（例如聚类失败），直接跳过。
                if cluster is None:
                    continue
                relabeled[labels[:, slot] > 0, cluster] = 1
            # chunk 起点按帧移换算成全局帧号，四舍五入避免累计误差。
            start = _round_half_up(
                chunk_index * self.window_shift / self.receptive_field_shift
            )
            counts[start : start + frame_count] += relabeled
            speaker_count_sum[start : start + frame_count] += labels.sum(axis=1)
            weight[start : start + frame_count] += 1
        # 末尾存在不足一个步长的补零窗口时，要把超出实际音频的尾帧裁掉。
        has_last_chunk = (
            sample_count > self.window_size
            and (sample_count - self.window_size) % self.window_shift > 0
        )
        if has_last_chunk:
            last_frame = min(sample_count // self.receptive_field_shift, num_frames - 1)
            counts = counts[: last_frame + 1]
            speaker_count_sum = speaker_count_sum[: last_frame + 1]
            weight = weight[: last_frame + 1]
        # 平均说话人数加 0.5 再截断，等价于四舍五入到整数人。
        speakers_per_frame = (speaker_count_sum / (weight + 1e-12) + 0.5).astype(
            np.int32
        )
        final_labels = np.zeros(counts.shape, dtype=bool)
        for frame_index in range(len(counts)):
            requested = min(int(speakers_per_frame[frame_index]), num_clusters)
            if requested <= 0:
                continue
            # 稳定排序保证同票时结果可复现，只保留票数大于 0 的 cluster。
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
        """把帧级布尔标签切成时间段并做间隔合并，返回分段元组和按首次出现排好的说话人顺序。"""
        interval_buckets: dict[int, list[tuple[int, int, float]]] = {}
        for item, cluster, silhouette in zip(
            embedded, assignments.tolist(), silhouettes.tolist()
        ):
            # 只有多个 cluster 时才敢丢掉低置信度 slot；单说话人场景丢了就啥也不剩。
            if silhouette < -2.0 and final_labels.shape[1] > 1:
                continue
            bucket = interval_buckets.setdefault(int(cluster), [])
            for start, end in item.slot.spans:
                bucket.append((start, end, max(float(silhouette), -2.0)))

        # 帧号到秒的换算：帧中心偏移半个感受野。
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
            # 一直活跃到结尾的区间要手动收尾。
            if active:
                raw_segments.append(
                    ((start_index * scale) + offset, (frame_count - 1) * scale + offset)
                )
            # 间隔小于 `min_duration_off` 的相邻段合并成一段。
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
                # 时长不超过 `min_duration_on` 的碎片直接丢弃。
                if segment_end_time - segment_start_time <= self.min_duration_on:
                    continue
                segment_start = int(segment_start_time * self.sample_rate)
                segment_end = int(segment_end_time * self.sample_rate)
                # 置信度取与该段时间重叠的 slot silhouette 均值，没有重叠就记 -2.0。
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
        # 说话人编号按首次出现时间重排成 0..n-1，保证输出稳定。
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
