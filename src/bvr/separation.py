"""Local diarization, target-speaker extraction, and music separation adapters."""

from __future__ import annotations

import tempfile
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

from .errors import ModelError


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


class SherpaDiarizer:
    """Pyannote segmentation + CAM++ embeddings + fast clustering via sherpa-onnx."""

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
        num_threads: int = 2,
        provider: str = "cpu",
    ):
        segmentation_model = Path(segmentation_model)
        embedding_model = Path(embedding_model)
        if not segmentation_model.is_file():
            raise ModelError(f"说话人分段模型不存在：{segmentation_model}")
        if not embedding_model.is_file():
            raise ModelError(f"说话人嵌入模型不存在：{embedding_model}")
        if not 0.0 <= boundary_padding_seconds <= 1.0:
            raise ValueError("boundary_padding_seconds must be between 0 and 1")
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
        self.boundary_padding_seconds = float(boundary_padding_seconds)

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
        result = self._diarizer.process(audio)
        rows = tuple(
            DiarizationSegment(
                start=float(segment.start),
                end=float(segment.end),
                speaker=int(segment.speaker),
                confidence=float(segment.confidence),
            )
            for segment in result.sort_by_start_time()
        )
        rows = pad_diarization_segments(
            rows,
            self.boundary_padding_seconds,
            duration_seconds=len(audio) / self.sample_rate,
        )
        return DiarizationResult(segments=rows, num_speakers=int(result.num_speakers))


class TargetSpeakerExtractor:
    """VoxLock target-speaker voice isolation.

    With a reference sample, it keeps that voice and suppresses competing
    speakers and background sound. Without a reference, VoxLock enrolls the
    loudest 3 seconds in the first 15 seconds as the extraction target.
    """

    sample_rate = 16000

    def __init__(
        self,
        enroll_model: Path | str,
        chunk_model: Path | str,
        *,
        num_threads: int = 2,
        provider: str = "cpu",
    ):
        self.enroll_model = Path(enroll_model)
        self.chunk_model = Path(chunk_model)
        if not self.enroll_model.is_file() or not self.chunk_model.is_file():
            raise ModelError("VoxLock 模型文件缺失")
        self.num_threads = int(num_threads)
        self.provider = provider
        self._auto = self._build("")

    def _build(self, voice_sample: str):
        config = sherpa_onnx.OfflineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
                    enroll_model=str(self.enroll_model),
                    chunk_model=str(self.chunk_model),
                    voice_sample=voice_sample,
                ),
                num_threads=self.num_threads,
                provider=self.provider,
                debug=False,
            )
        )
        if not config.validate():
            raise ModelError("VoxLock 配置无效")
        return sherpa_onnx.OfflineSpeechDenoiser(config)

    def extract(
        self,
        samples: np.ndarray,
        reference: np.ndarray | None = None,
    ) -> np.ndarray:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if len(audio) == 0:
            return audio.copy()
        if reference is None:
            denoiser = self._auto
            output = denoiser.run(audio.tolist(), self.sample_rate)
        else:
            ref = np.ascontiguousarray(reference, dtype=np.float32)
            if len(ref) == 0:
                raise ValueError("参考声纹不能为空")
            with tempfile.TemporaryDirectory(prefix="bvr-voxlock-") as directory:
                reference_path = Path(directory) / "reference.wav"
                sf.write(reference_path, ref, self.sample_rate, subtype="FLOAT")
                denoiser = self._build(str(reference_path))
                output = denoiser.run(audio.tolist(), self.sample_rate)
        result = np.asarray(output.samples, dtype=np.float32)
        if len(result) < len(audio):
            result = np.pad(result, (0, len(audio) - len(result)))
        return np.ascontiguousarray(result[: len(audio)], dtype=np.float32)


class SpleeterSeparator:
    """Spleeter 2-stem ONNX separation: vocals and accompaniment."""

    def __init__(
        self,
        vocals_model: Path | str,
        accompaniment_model: Path | str,
        *,
        num_threads: int = 2,
        provider: str = "cpu",
    ):
        vocals_model = Path(vocals_model)
        accompaniment_model = Path(accompaniment_model)
        if not vocals_model.is_file() or not accompaniment_model.is_file():
            raise ModelError("Spleeter 模型文件缺失")
        config = sherpa_onnx.OfflineSourceSeparationConfig(
            model=sherpa_onnx.OfflineSourceSeparationModelConfig(
                spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                    vocals=str(vocals_model),
                    accompaniment=str(accompaniment_model),
                ),
                num_threads=num_threads,
                provider=provider,
                debug=False,
            )
        )
        if not config.validate():
            raise ModelError("Spleeter 配置无效")
        self._separator = sherpa_onnx.OfflineSourceSeparation(config)

    def separate(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> tuple[np.ndarray, np.ndarray]:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if len(audio) == 0:
            return audio.copy(), audio.copy()
        stereo = np.ascontiguousarray(np.stack([audio, audio]))
        output = self._separator.process(samples=stereo, sample_rate=int(sample_rate))
        if len(output.stems) != 2:
            raise ModelError(f"Spleeter 应返回 2 条 stem，实际返回 {len(output.stems)}")
        result = []
        for stem in output.stems:
            mono = np.mean(np.asarray(stem.data, dtype=np.float32), axis=0)
            if output.sample_rate != sample_rate:
                divisor = gcd(int(output.sample_rate), int(sample_rate))
                mono = resample_poly(
                    mono,
                    int(sample_rate) // divisor,
                    int(output.sample_rate) // divisor,
                ).astype(np.float32)
            if len(mono) < len(audio):
                mono = np.pad(mono, (0, len(audio) - len(mono)))
            result.append(np.ascontiguousarray(mono[: len(audio)], dtype=np.float32))
        return result[0], result[1]
