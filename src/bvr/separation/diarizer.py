"""Speaker-diarization adapter."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly

from ..adaptive_diarization import AdaptivePyannoteDiarizer
from ..diarization_types import (
    DiarizationResult,
    DiarizationSegment,
    pad_diarization_segments,
)
from ..errors import ModelError
from ..speaker_clustering import SPEAKER_COUNT_MODES


class SherpaDiarizer:
    """Diarization facade with adaptive and legacy threshold modes.

    ``adaptive`` uses Sherpa-style chunk/speaker-slot embeddings and selects an
    anonymous speaker count with silhouette model selection. ``threshold``
    preserves Sherpa's original fixed-threshold fast clustering. A positive
    ``num_speakers`` always fixes the count.
    """

    def __init__(
        self,
        segmentation_model: Path | str,
        embedding_model: Path | str,
        *,
        num_speakers: int = -1,
        cluster_threshold: float = 0.5,
        min_duration_on: float = 0.3,
        min_duration_off: float = 0.5,
        boundary_padding_seconds: float = 0.25,
        speaker_count_mode: str = "adaptive",
        min_speaker_eigengap: float = 0.01,
        min_cluster_weight_ratio: float = 0.03,
        min_solo_evidence_seconds: float = 1.0,
        max_speakers: int = 8,
        num_threads: int = 2,
        provider: str = "cpu",
    ):
        segmentation_model = Path(segmentation_model)
        embedding_model = Path(embedding_model)
        if not segmentation_model.is_file():
            raise ModelError(f"说话人分段模型不存在：{segmentation_model}")
        if not embedding_model.is_file():
            raise ModelError(f"说话人嵌入模型不存在：{embedding_model}")
        if speaker_count_mode not in SPEAKER_COUNT_MODES:
            raise ValueError("speaker_count_mode 必须是 adaptive 或 threshold")
        if not 0.0 <= min_speaker_eigengap <= 1.0:
            raise ValueError("min_speaker_eigengap must be between 0 and 1")
        if not 0.0 <= min_cluster_weight_ratio < 0.5:
            raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
        if not 0.0 <= min_solo_evidence_seconds <= 10.0:
            raise ValueError("min_solo_evidence_seconds must be between 0 and 10")
        if not 0.0 <= boundary_padding_seconds <= 1.0:
            raise ValueError("boundary_padding_seconds must be between 0 and 1")
        if min_duration_on <= 0 or min_duration_off < 0:
            raise ValueError("Diarization durations must be valid")
        if max_speakers < 1:
            raise ValueError("max_speakers must be positive")

        self.num_speakers = int(num_speakers)
        self.speaker_count_mode = speaker_count_mode
        self.boundary_padding_seconds = float(boundary_padding_seconds)
        self._adaptive: AdaptivePyannoteDiarizer | None = None
        self._diarizer = None
        if speaker_count_mode == "adaptive" and self.num_speakers == -1:
            self.sample_rate = 16000
            self._adaptive = AdaptivePyannoteDiarizer(
                segmentation_model,
                embedding_model,
                max_speakers=max_speakers,
                min_speaker_eigengap=min_speaker_eigengap,
                min_cluster_weight_ratio=min_cluster_weight_ratio,
                min_solo_evidence_seconds=min_solo_evidence_seconds,
                min_duration_on=min_duration_on,
                min_duration_off=min_duration_off,
                boundary_padding_seconds=boundary_padding_seconds,
                num_threads=num_threads,
                provider=provider,
            )
            self.sample_rate = self._adaptive.sample_rate
            return

        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation_model),
                    window_shift_ratio=0.1,
                ),
                num_threads=num_threads,
                provider=provider,
                debug=False,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding_model),
                num_threads=num_threads,
                provider=provider,
                debug=False,
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=int(num_speakers),
                threshold=float(cluster_threshold),
                compute_confidence=True,
            ),
            min_duration_on=float(min_duration_on),
            min_duration_off=float(min_duration_off),
        )
        if not config.validate():
            raise ModelError("说话人日志配置无效")
        self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        self.sample_rate = int(self._diarizer.sample_rate)

    def local_activity(
        self, signals: list[np.ndarray], offset: int
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Read unclustered local activity when the adaptive backend is available."""
        return (
            self._adaptive.local_activity(signals, offset) if self._adaptive else None
        )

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
        if self._adaptive is not None:
            return self._adaptive.process(audio, self.sample_rate)
        assert self._diarizer is not None
        result = self._diarizer.process(audio)
        raw_rows = tuple(
            DiarizationSegment(
                start=float(segment.start),
                end=float(segment.end),
                speaker=int(segment.speaker),
                confidence=float(segment.confidence),
            )
            for segment in result.sort_by_start_time()
        )
        rows = pad_diarization_segments(
            raw_rows,
            self.boundary_padding_seconds,
            duration_seconds=len(audio) / self.sample_rate,
        )
        return DiarizationResult(
            segments=rows,
            num_speakers=int(result.num_speakers),
            raw_segments=raw_rows,
        )
