"""Segmentation model initialization, batch inference, and chunk metadata."""

from __future__ import annotations

import itertools
import threading
from pathlib import Path

import numpy as np

from ..errors import ModelError
from .backends import _build_embedding_extractor, _create_onnx_session
from .state import _AdaptiveState


class _AdaptiveRuntimeMixin(_AdaptiveState):
    window_shift_ratio = 0.1
    overlap_embedding_weight = 0.20
    min_solo_evidence_seconds = 1.0

    def __init__(
        self,
        segmentation_model: Path | str,
        embedding_model: Path | str,
        *,
        max_speakers: int = 8,
        min_speaker_eigengap: float = 0.01,
        min_cluster_weight_ratio: float = 0.03,
        min_solo_evidence_seconds: float = 1.0,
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
        if not 0.0 <= min_solo_evidence_seconds <= 10.0:
            raise ValueError("min_solo_evidence_seconds must be between 0 and 10")
        if min_duration_on <= 0 or min_duration_off < 0:
            raise ValueError("Diarization durations must be valid")
        if not 0.0 <= boundary_padding_seconds <= 1.0:
            raise ValueError("boundary_padding_seconds must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.max_speakers = int(max_speakers)
        self.min_speaker_eigengap = float(min_speaker_eigengap)
        self.min_cluster_weight_ratio = float(min_cluster_weight_ratio)
        self.min_solo_evidence_seconds = float(min_solo_evidence_seconds)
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
        self.receptive_field_shift = int(metadata.get("receptive_field_shift", "0"))
        self.receptive_field_size = int(metadata.get("receptive_field_size", "0"))
        self.local_speaker_slots = int(metadata.get("num_speakers", "0"))
        self.num_classes = int(metadata.get("num_classes", "0"))
        self.powerset_max_classes = int(metadata.get("powerset_max_classes", "0"))
        if (
            self.window_size <= 0
            or self.receptive_field_shift <= 0
            or self.receptive_field_size <= 0
            or self.local_speaker_slots <= 0
            or self.powerset_max_classes not in {1, 2}
        ):
            raise ModelError("pyannote 分段模型元数据不完整或不受支持")
        self.window_shift = max(1, int(self.window_shift_ratio * self.window_size))
        self.min_solo_evidence_samples = round(
            self.min_solo_evidence_seconds * self.sample_rate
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

    def _label_windows(self, windows: np.ndarray) -> np.ndarray:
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
            or output.shape[0] != len(windows)
            or output.shape[2] != self.num_classes
        ):
            raise ModelError(f"pyannote 分段输出形状异常：{output.shape}")
        return self.powerset_mapping[np.argmax(output, axis=2)]

    def local_activity(
        self, signals: list[np.ndarray], offset: int
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Frame-aligned local speaker slots for several versions of the same excerpt."""
        if not signals or offset < 0:
            return None
        n = len(signals[0])
        if (
            not n
            or offset + n > self.window_size
            or any(s.shape != (n,) for s in signals)
        ):
            return None
        windows = np.zeros((len(signals), 1, self.window_size), dtype=np.float32)
        windows[:, 0, offset : offset + n] = np.stack(signals)
        with self._lock:
            labels = self._label_windows(windows)
        center = (
            self.receptive_field_size // 2
            + np.arange(labels.shape[1]) * self.receptive_field_shift
        )
        keep = (center >= offset) & (center < offset + n)
        return (
            labels[:, keep, :],
            center[keep] - offset,
            self.receptive_field_shift / self.sample_rate,
        )

    def _run_segmentation(self, audio: np.ndarray) -> np.ndarray:
        total = self._chunk_count(len(audio))
        if total == 0:
            return np.zeros((0, 0, self.local_speaker_slots), dtype=np.uint8)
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
            labels = self._label_windows(windows)
            if output_frames is None:
                output_frames = int(labels.shape[1])
                raw_labels = np.empty(
                    (total, output_frames, self.local_speaker_slots),
                    dtype=np.uint8,
                )
            assert raw_labels is not None
            raw_labels[batch_start:batch_end] = labels
        assert raw_labels is not None
        return raw_labels
