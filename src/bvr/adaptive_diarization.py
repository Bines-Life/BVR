"""Adaptive pyannote diarization over Sherpa-style chunk speaker embeddings."""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sherpa_onnx
from scipy.signal import resample_poly

from .diarization_types import (
    DiarizationResult,
    DiarizationSegment,
    pad_diarization_segments,
)
from .embedding import l2_normalize
from .errors import ModelError
from .speaker_clustering import cluster_speaker_embeddings


@dataclass(frozen=True)
class _ChunkSlot:
    chunk: int
    slot: int
    spans: tuple[tuple[int, int], ...]
    active_samples: int


@dataclass(frozen=True)
class _EmbeddedSlot:
    slot: _ChunkSlot
    embedding: np.ndarray


def _create_onnx_session(model: Path, *, num_threads: int, provider: str):
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(num_threads)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    normalized = provider.strip().casefold()
    provider_name = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }.get(normalized, "CPUExecutionProvider")
    available = ort.get_available_providers()
    providers = [provider_name] if provider_name in available else ["CPUExecutionProvider"]
    try:
        return ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=providers,
        )
    except Exception as exc:
        raise ModelError(f"无法加载说话人分段模型：{exc}") from exc


def _build_embedding_extractor(model: Path, *, num_threads: int, provider: str):
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model),
        num_threads=int(num_threads),
        provider=provider,
        debug=False,
    )
    if not config.validate():
        raise ModelError("说话人嵌入提取器配置无效")
    try:
        return sherpa_onnx.SpeakerEmbeddingExtractor(config)
    except Exception as exc:
        raise ModelError(f"无法加载说话人嵌入模型：{exc}") from exc


def _round_half_up(value: float) -> int:
    return int(np.floor(value + 0.5))


class AdaptivePyannoteDiarizer:
    """Cluster per-chunk speaker-slot embeddings and estimate speaker count.

    The local segmentation and slot construction mirror Sherpa's pyannote
    pipeline, including overlap exclusion and the 20% active-speech filter.
    The difference is that speaker count and final clustering are chosen by the
    anonymous silhouette model instead of one fixed cosine threshold.
    """

    window_shift_ratio = 0.1
    min_active_ratio = 0.2

    def __init__(
        self,
        segmentation_model: Path | str,
        embedding_model: Path | str,
        *,
        max_speakers: int = 8,
        min_speaker_eigengap: float = 0.01,
        min_cluster_weight_ratio: float = 0.01,
        min_duration_on: float = 0.3,
        min_duration_off: float = 0.5,
        boundary_padding_seconds: float = 0.25,
        num_threads: int = 2,
        provider: str = "cpu",
        batch_size: int = 32,
    ):
        self.segmentation_model = Path(segmentation_model)
        self.embedding_model = Path(embedding_model)
        if not self.segmentation_model.is_file():
            raise ModelError(f"说话人分段模型不存在：{self.segmentation_model}")
        if not self.embedding_model.is_file():
            raise ModelError(f"说话人嵌入模型不存在：{self.embedding_model}")
        if max_speakers < 1:
            raise ValueError("max_speakers must be positive")
        if not 0.0 <= min_speaker_eigengap <= 1.0:
            raise ValueError("min_speaker_eigengap must be between 0 and 1")
        if not 0.0 <= min_cluster_weight_ratio < 0.5:
            raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
        if min_duration_on <= 0 or min_duration_off < 0:
            raise ValueError("Diarization durations must be valid")
        if not 0.0 <= boundary_padding_seconds <= 1.0:
            raise ValueError("boundary_padding_seconds must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.max_speakers = int(max_speakers)
        self.min_speaker_eigengap = float(min_speaker_eigengap)
        self.min_cluster_weight_ratio = float(min_cluster_weight_ratio)
        self.min_duration_on = float(min_duration_on)
        self.min_duration_off = float(min_duration_off)
        self.boundary_padding_seconds = float(boundary_padding_seconds)
        self.batch_size = int(batch_size)
        self.provider = provider
        self.num_threads = int(num_threads)
        self.sample_rate = 16000
        self._lock = threading.RLock()

        self._session = _create_onnx_session(
            self.segmentation_model,
            num_threads=num_threads,
            provider=provider,
        )
        self._embedder = _build_embedding_extractor(
            self.embedding_model,
            num_threads=num_threads,
            provider=provider,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        metadata = self._session.get_modelmeta().custom_metadata_map
        self.sample_rate = int(metadata.get("sample_rate", "16000"))
        if self.sample_rate != 16000:
            raise ModelError(
                f"自适应日志当前仅支持 16000 Hz 分段模型，收到 {self.sample_rate}"
            )
        self.window_size = int(metadata.get("window_size", "0"))
        self.receptive_field_shift = int(
            metadata.get("receptive_field_shift", "0")
        )
        self.receptive_field_size = int(
            metadata.get("receptive_field_size", "0")
        )
        self.local_speaker_slots = int(metadata.get("num_speakers", "0"))
        self.num_classes = int(metadata.get("num_classes", "0"))
        self.powerset_max_classes = int(
            metadata.get("powerset_max_classes", "0")
        )
        if (
            self.window_size <= 0
            or self.receptive_field_shift <= 0
            or self.receptive_field_size <= 0
            or self.local_speaker_slots <= 0
            or self.powerset_max_classes not in {1, 2}
        ):
            raise ModelError("pyannote 分段模型元数据不完整或不受支持")
        self.window_shift = max(
            1, int(self.window_shift_ratio * self.window_size)
        )
        self.min_active_samples = max(
            1, int(self.min_active_ratio * self.window_size)
        )
        self.powerset_mapping = self._build_powerset_mapping()
        self.embedding_dim = int(self._embedder.dim)
        if self.embedding_dim <= 0:
            raise ModelError("说话人嵌入模型返回了无效维度")

    def _build_powerset_mapping(self) -> np.ndarray:
        rows: list[np.ndarray] = [np.zeros(self.local_speaker_slots, dtype=np.uint8)]
        for size in range(1, self.powerset_max_classes + 1):
            for combination in itertools.combinations(
                range(self.local_speaker_slots), size
            ):
                row = np.zeros(self.local_speaker_slots, dtype=np.uint8)
                row[list(combination)] = 1
                rows.append(row)
        mapping = np.stack(rows)
        if self.num_classes != len(mapping):
            raise ModelError(
                "pyannote powerset 类别数与模型元数据不一致："
                f"{len(mapping)} != {self.num_classes}"
            )
        return mapping

    def _chunk_count(self, sample_count: int) -> int:
        if sample_count <= 0:
            return 0
        if sample_count <= self.window_size:
            return 1
        base = (sample_count - self.window_size) // self.window_shift + 1
        has_last = ((sample_count - self.window_size) % self.window_shift) > 0
        return base + int(has_last)

    def _run_segmentation(self, audio: np.ndarray) -> np.ndarray:
        total = self._chunk_count(len(audio))
        if total == 0:
            return np.zeros(
                (0, 0, self.local_speaker_slots), dtype=np.uint8
            )
        output_frames: int | None = None
        raw_labels: np.ndarray | None = None
        for batch_start in range(0, total, self.batch_size):
            batch_end = min(total, batch_start + self.batch_size)
            windows = np.zeros(
                (batch_end - batch_start, 1, self.window_size),
                dtype=np.float32,
            )
            for row, chunk_index in enumerate(range(batch_start, batch_end)):
                offset = chunk_index * self.window_shift
                chunk = audio[offset : min(len(audio), offset + self.window_size)]
                windows[row, 0, : len(chunk)] = chunk
            try:
                output = self._session.run(
                    [self._output_name],
                    {self._input_name: windows},
                )[0]
            except Exception as exc:
                raise ModelError(f"pyannote 分段推理失败：{exc}") from exc
            output = np.asarray(output)
            if (
                output.ndim != 3
                or output.shape[0] != batch_end - batch_start
                or output.shape[2] != self.num_classes
            ):
                raise ModelError(f"pyannote 分段输出形状异常：{output.shape}")
            if output_frames is None:
                output_frames = int(output.shape[1])
                raw_labels = np.empty(
                    (total, output_frames, self.local_speaker_slots),
                    dtype=np.uint8,
                )
            assert raw_labels is not None
            raw_labels[batch_start:batch_end] = self.powerset_mapping[
                np.argmax(output, axis=2)
            ]
        assert raw_labels is not None
        return raw_labels

    def _build_slots(
        self, excluded_labels: np.ndarray, sample_count: int
    ) -> list[_ChunkSlot]:
        slots: list[_ChunkSlot] = []
        for chunk_index, labels in enumerate(excluded_labels):
            frame_count = labels.shape[0]
            if frame_count == 0:
                continue
            offset = chunk_index * self.window_shift
            for slot in range(self.local_speaker_slots):
                active = labels[:, slot]
                if int(np.sum(active)) < 10:
                    continue
                spans: list[tuple[int, int]] = []
                is_active = False
                start_frame = 0
                for frame_index, value in enumerate(active.tolist()):
                    if value and not is_active:
                        is_active = True
                        start_frame = frame_index
                    elif not value and is_active:
                        is_active = False
                        start_sample = (
                            int(start_frame / frame_count * self.window_size)
                            + offset
                        )
                        end_sample = (
                            int(frame_index / frame_count * self.window_size)
                            + offset
                        )
                        if end_sample > start_sample:
                            spans.append((start_sample, end_sample))
                if is_active:
                    start_sample = (
                        int(start_frame / frame_count * self.window_size) + offset
                    )
                    end_sample = (
                        int(
                            (frame_count - 1)
                            / frame_count
                            * self.window_size
                        )
                        + offset
                    )
                    if end_sample > start_sample:
                        spans.append((start_sample, end_sample))
                active_samples = sum(
                    max(0, min(end, sample_count) - start)
                    for start, end in spans
                )
                if spans:
                    slots.append(
                        _ChunkSlot(
                            chunk=chunk_index,
                            slot=slot,
                            spans=tuple(spans),
                            active_samples=active_samples,
                        )
                    )
        return slots

    def _embed_slots(
        self, audio: np.ndarray, slots: list[_ChunkSlot]
    ) -> list[_EmbeddedSlot]:
        embedded: list[_EmbeddedSlot] = []
        sample_count = len(audio)
        for slot in slots:
            stream = self._embedder.create_stream()
            for start, end in slot.spans:
                clipped_end = min(end, sample_count)
                if clipped_end <= start:
                    continue
                chunk = np.ascontiguousarray(audio[start:clipped_end], dtype=np.float32)
                stream.accept_waveform(float(self.sample_rate), chunk)
            stream.input_finished()
            if not self._embedder.is_ready(stream):
                continue
            vector = np.asarray(self._embedder.compute(stream), dtype=np.float32)
            if (
                vector.shape != (self.embedding_dim,)
                or not np.all(np.isfinite(vector))
            ):
                continue
            embedded.append(_EmbeddedSlot(slot=slot, embedding=vector))
        return embedded

    @staticmethod
    def _assignment_silhouettes(
        normalized: np.ndarray,
        assignments: np.ndarray,
        centroids: np.ndarray,
    ) -> np.ndarray:
        count = len(centroids)
        if count <= 1:
            return np.full(len(normalized), -2.0, dtype=np.float64)
        distances = np.clip(1.0 - normalized @ centroids.T, 0.0, 2.0)
        values = np.zeros(len(normalized), dtype=np.float64)
        for index, cluster in enumerate(assignments.tolist()):
            own = float(distances[index, cluster])
            others = [
                float(distances[index, other])
                for other in range(count)
                if other != cluster
            ]
            nearest = min(others)
            denominator = max(own, nearest)
            values[index] = (
                (nearest - own) / denominator if denominator > 1e-12 else 0.0
            )
        return values

    def _cluster_slots(
        self, embedded: list[_EmbeddedSlot]
    ):
        vectors = np.stack([item.embedding for item in embedded]).astype(
            np.float32, copy=False
        )
        active = np.asarray(
            [item.slot.active_samples for item in embedded],
            dtype=np.float64,
        )
        cluster_indices = np.flatnonzero(active >= self.min_active_samples)
        if len(cluster_indices) < 2:
            cluster_indices = np.arange(len(vectors))
        clustered = cluster_speaker_embeddings(
            vectors[cluster_indices],
            weights=active[cluster_indices],
            max_speakers=self.max_speakers,
            min_silhouette=0.05,
            count_mode="spectral",
            min_eigengap=self.min_speaker_eigengap,
            min_cluster_weight_ratio=self.min_cluster_weight_ratio,
            complexity_penalty=0.75,
        )
        normalized = np.stack([l2_normalize(vector) for vector in vectors])
        centroids = np.stack(clustered.centroids)
        assignments = np.argmax(normalized @ centroids.T, axis=1).astype(
            np.int64
        )
        assignments[cluster_indices] = np.asarray(
            clustered.labels, dtype=np.int64
        )
        silhouettes = self._assignment_silhouettes(
            normalized, assignments, centroids
        )
        silhouettes[cluster_indices] = np.asarray(
            clustered.point_silhouettes, dtype=np.float64
        )
        return clustered, assignments, silhouettes, len(cluster_indices)

    def _finalize_raw_labels(
        self,
        raw_labels: np.ndarray,
        cluster_by_slot: dict[tuple[int, int], int],
        num_clusters: int,
        sample_count: int,
    ) -> np.ndarray:
        chunk_count, frame_count, _ = raw_labels.shape
        num_frames = (
            self.window_size
            + (chunk_count - 1) * self.window_shift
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
            last_frame = min(
                sample_count // self.receptive_field_shift, num_frames - 1
            )
            counts = counts[: last_frame + 1]
            speaker_count_sum = speaker_count_sum[: last_frame + 1]
            weight = weight[: last_frame + 1]
        speakers_per_frame = (
            speaker_count_sum / (weight + 1e-12) + 0.5
        ).astype(np.int32)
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
            bucket = interval_buckets.setdefault(int(cluster), [])
            for start, end in item.slot.spans:
                bucket.append((start, end, float(silhouette)))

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
                    and segment_start_time - merged[-1][1]
                    < self.min_duration_off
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
                confidence = (
                    float(np.mean(overlapping)) if overlapping else -2.0
                )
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

    def process(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> DiarizationResult:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if sample_rate != self.sample_rate:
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
        with self._lock:
            raw_labels = self._run_segmentation(audio)
            if raw_labels.size == 0:
                return DiarizationResult(segments=(), num_speakers=0)
            excluded = raw_labels.copy()
            excluded[excluded.sum(axis=2) >= 2] = 0
            slots = self._build_slots(excluded, len(audio))
            embedded = self._embed_slots(audio, slots)
            if not embedded:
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
                )

            clustered, assignments, silhouettes, kept_count = self._cluster_slots(
                embedded
            )
            cluster_by_slot = {
                (item.slot.chunk, item.slot.slot): int(cluster)
                for item, cluster in zip(embedded, assignments.tolist())
            }
            final_labels = self._finalize_raw_labels(
                raw_labels,
                cluster_by_slot,
                clustered.num_speakers,
                len(audio),
            )
            segments, order = self._segments_from_labels(
                final_labels, embedded, assignments, silhouettes
            )
            padding = pad_diarization_segments(
                segments,
                self.boundary_padding_seconds,
                duration_seconds=len(audio) / self.sample_rate,
            )
            centroids = tuple(clustered.centroids[label] for label in order)
            summary = clustered.summary()
            summary.update(
                {
                    "backend": "chunk-slot-adaptive",
                    "input_chunks": len(raw_labels),
                    "chunk_slots": len(slots),
                    "valid_embeddings": len(embedded),
                    "kept_embeddings": kept_count,
                    "min_active_ratio": self.min_active_ratio,
                    "num_speakers": len(order),
                }
            )
            return DiarizationResult(
                segments=padding,
                num_speakers=len(order),
                cluster_centroids=centroids,
                clustering=summary,
            )
