"""自适应说话人日志的端到端推理与降级编排喵。从原始波形一路走到分段结果。"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from ..diarization_types import (
    DiarizationResult,
    DiarizationSegment,
    pad_diarization_segments,
)
from .state import _AdaptiveState


class _AdaptiveProcessMixin(_AdaptiveState):
    """把分段、slot 构建、嵌入聚类、时间轴重建串成一条推理链的混入类喵。"""

    def process(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> DiarizationResult:
        """对单条波形做完整说话人日志，返回分段、说话人数和聚类摘要。

        采样率不是模型采样率时会先重采样；空输入或分段结果为空时返回零说话人的空结果。
        """
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if sample_rate != self.sample_rate:
            # 用 gcd 约分后做多相重采样，避免浮点比值带来的漂移。
            divisor = gcd(int(sample_rate), self.sample_rate)
            audio = np.ascontiguousarray(
                resample_poly(
                    audio,
                    self.sample_rate // divisor,
                    int(sample_rate) // divisor,
                ),
                dtype=np.float32,
            )
        if len(audio) == 0:
            return DiarizationResult(segments=(), num_speakers=0)
        # 整个推理链持有可重入锁，防止并发调用把 session 和 embedder 搅在一起。
        with self._lock:
            raw_labels = self._run_segmentation(audio)
            if raw_labels.size == 0:
                return DiarizationResult(segments=(), num_speakers=0)
            slots = self._build_slots(raw_labels, len(audio))
            embedded = self._embed_slots(audio, slots)
            if not embedded:
                # 一条嵌入都没拿到时降级：按 chunk 内局部 slot 直接编号，不聚类。
                cluster_by_slot = {
                    (chunk_index, slot): slot
                    for chunk_index in range(len(raw_labels))
                    for slot in range(self.local_speaker_slots)
                }
                final_labels = self._finalize_raw_labels(
                    raw_labels,
                    cluster_by_slot,
                    self.local_speaker_slots,
                    len(audio),
                )
                fallback_segments, order = self._segments_from_labels(
                    final_labels,
                    [],
                    np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.float64),
                )
                segments = pad_diarization_segments(
                    fallback_segments,
                    self.boundary_padding_seconds,
                    duration_seconds=len(audio) / self.sample_rate,
                )
                return DiarizationResult(
                    segments=segments,
                    num_speakers=len(order),
                    clustering={
                        "num_speakers": len(order),
                        "estimated": False,
                        "method": "local-slot-fallback",
                        "fallback_reason": "no_ready_embeddings",
                    },
                    raw_segments=fallback_segments,
                )

            clustered, assignments, silhouettes, kept_count = self._cluster_slots(
                embedded
            )
            # assignments < 0 表示该 slot 没进入聚类，时间轴上直接跳过它。
            timeline_positions = np.flatnonzero(assignments >= 0)
            timeline_embedded = [
                embedded[int(position)] for position in timeline_positions
            ]
            timeline_assignments = assignments[timeline_positions]
            timeline_silhouettes = silhouettes[timeline_positions]
            # silhouette < -2.5 的点是强制重分配或低置信度的，别拿来当可靠证据喵。
            reliable_positions = np.flatnonzero(
                (assignments >= 0) & (silhouettes >= -2.5)
            )
            reliable_embedded = [
                embedded[int(position)] for position in reliable_positions
            ]
            reliable_assignments = assignments[reliable_positions]
            reliable_silhouettes = silhouettes[reliable_positions]
            cluster_by_slot = {
                (item.slot.chunk, item.slot.slot): int(cluster)
                for item, cluster in zip(
                    timeline_embedded, timeline_assignments.tolist()
                )
            }
            final_labels = self._finalize_raw_labels(
                raw_labels,
                cluster_by_slot,
                clustered.num_speakers,
                len(audio),
            )
            segments, order = self._segments_from_labels(
                final_labels,
                timeline_embedded,
                timeline_assignments,
                timeline_silhouettes,
            )
            padding = pad_diarization_segments(
                segments,
                self.boundary_padding_seconds,
                duration_seconds=len(audio) / self.sample_rate,
            )
            # 可靠子集走第二遍标签重建，作为 `reliable_segments` 的候选；编号稍后对齐回主结果。
            reliable_cluster_by_slot = {
                (item.slot.chunk, item.slot.slot): int(cluster)
                for item, cluster in zip(
                    reliable_embedded, reliable_assignments.tolist()
                )
            }
            reliable_labels = self._finalize_raw_labels(
                raw_labels,
                reliable_cluster_by_slot,
                clustered.num_speakers,
                len(audio),
            )
            reliable_raw_segments, reliable_order = self._segments_from_labels(
                reliable_labels,
                reliable_embedded,
                reliable_assignments,
                reliable_silhouettes,
            )
            # 把可靠子集自己的 speaker 编号映射到主结果的 `order` 编号上，两边才能对齐。
            cluster_to_speaker = {
                cluster: speaker for speaker, cluster in enumerate(order)
            }
            if reliable_order:
                old_to_cluster = {
                    old: cluster for old, cluster in enumerate(reliable_order)
                }
                reliable_raw_segments = tuple(
                    DiarizationSegment(
                        start=segment.start,
                        end=segment.end,
                        speaker=cluster_to_speaker[old_to_cluster[segment.speaker]],
                        confidence=segment.confidence,
                    )
                    for segment in reliable_raw_segments
                )
            reliable_padding = pad_diarization_segments(
                reliable_raw_segments,
                self.boundary_padding_seconds,
                duration_seconds=len(audio) / self.sample_rate,
            )
            centroids = tuple(clustered.centroids[label] for label in order)
            summary = clustered.summary()
            # 摘要里补齐后端名、embedding 统计和最终说话人数，方便上层排查。
            summary.update(
                {
                    "backend": "chunk-slot-adaptive",
                    "input_chunks": len(raw_labels),
                    "chunk_slots": len(slots),
                    "valid_embeddings": len(embedded),
                    "kept_embeddings": kept_count,
                    "reassigned_embeddings": max(
                        0, len(timeline_positions) - kept_count
                    ),
                    "solo_embeddings": sum(
                        not item.slot.overlap_only for item in reliable_embedded
                    ),
                    "overlap_only_embeddings": sum(
                        item.slot.overlap_only for item in reliable_embedded
                    ),
                    "num_speakers": len(order),
                }
            )
            return DiarizationResult(
                segments=padding,
                num_speakers=len(order),
                cluster_centroids=centroids,
                clustering=summary,
                reliable_segments=reliable_padding,
                raw_segments=segments,
            )
