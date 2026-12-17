"""Local diarization, target-speaker extraction, and music separation adapters."""

from __future__ import annotations

import tempfile
import threading
from math import gcd
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

from .adaptive_diarization import AdaptivePyannoteDiarizer
from .diarization_types import (
    DiarizationResult,
    DiarizationSegment,
    pad_diarization_segments,
)
from .errors import ModelError
from .speaker_clustering import SPEAKER_COUNT_MODES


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
            raise ValueError(
                "min_cluster_weight_ratio must be between 0 and 0.5"
            )
        if not 0.0 <= min_solo_evidence_seconds <= 10.0:
            raise ValueError(
                "min_solo_evidence_seconds must be between 0 and 10"
            )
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


class SepFormerSeparator:
    """Optional SpeechBrain SepFormer-Libri3Mix blind separator.

    The pretrained model consumes 8 kHz mono audio and returns a fixed three
    speaker streams. Outputs are converted back to BVR's 16 kHz analysis rate
    and aligned exactly to the input length. Torch/SpeechBrain are imported
    lazily so the core package keeps its lightweight ONNX-only installation.
    """

    sample_rate = 16000
    model_sample_rate = 8000
    num_sources = 3

    def __init__(self, model_dir: Path | str):
        import torch
        from speechbrain.inference.separation import SepformerSeparation

        self.model_dir = Path(model_dir)
        required = (
            "hyperparams.yaml",
            "encoder.ckpt",
            "decoder.ckpt",
            "masknet.ckpt",
        )
        if not all((self.model_dir / name).is_file() for name in required):
            raise ModelError(f"SepFormer 模型文件缺失：{self.model_dir}")
        self._torch = torch
        try:
            self._model = SepformerSeparation.from_hparams(
                source=str(self.model_dir),
                savedir=str(self.model_dir),
                run_opts={"device": "cpu"},
            )
        except Exception as exc:
            raise ModelError(f"无法加载 SepFormer 模型：{exc}") from exc
        self._lock = threading.RLock()

    def separate(self, samples: np.ndarray) -> tuple[np.ndarray, ...]:
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if len(audio) == 0:
            return tuple(np.zeros(0, dtype=np.float32) for _ in range(self.num_sources))
        downsampled = resample_poly(
            audio,
            self.model_sample_rate // gcd(self.model_sample_rate, self.sample_rate),
            self.sample_rate // gcd(self.model_sample_rate, self.sample_rate),
        ).astype(np.float32)
        tensor = self._torch.from_numpy(downsampled).unsqueeze(0)
        with self._lock, self._torch.no_grad():
            output = self._model.separate_batch(tensor).detach().cpu().numpy()[0]
        if output.ndim != 2 or output.shape[1] != self.num_sources:
            raise ModelError(f"SepFormer 输出形状异常：{output.shape}")
        separated: list[np.ndarray] = []
        for source in range(self.num_sources):
            upsampled = resample_poly(
                output[:, source],
                self.sample_rate // gcd(self.model_sample_rate, self.sample_rate),
                self.model_sample_rate // gcd(self.model_sample_rate, self.sample_rate),
            ).astype(np.float32)
            if len(upsampled) < len(audio):
                upsampled = np.pad(upsampled, (0, len(audio) - len(upsampled)))
            separated.append(
                np.ascontiguousarray(upsampled[: len(audio)], dtype=np.float32)
            )
        return tuple(separated)


def _suppress_boundary_outliers(
    region: np.ndarray,
    neighbor: np.ndarray,
    outlier_pad: int,
) -> None:
    if len(region) == 0 or len(neighbor) == 0:
        return
    neighbor_scale = float(np.percentile(np.abs(neighbor), 95.0))
    threshold = max(1.0, 8.0 * neighbor_scale)
    outliers = np.flatnonzero(np.abs(region) > threshold)
    if outliers.size == 0:
        return
    mask = np.zeros(len(region), dtype=bool)
    for index in outliers:
        mask[
            max(0, int(index) - outlier_pad) : min(
                len(region),
                int(index) + outlier_pad + 1,
            )
        ] = True
    region[mask] = 0.0


class SpleeterSeparator:
    """Spleeter 2-stem ONNX separation: vocals and accompaniment.

    The ONNX Spleeter graph can emit a large impulse near both ends of each
    output stem. Short guards locate those graph-boundary artifacts and clear
    only their immediate neighborhood while retaining the requested audio.
    """

    _BOUNDARY_TRANSIENT_SECONDS = 0.032
    _BOUNDARY_OUTLIER_PAD_SECONDS = 0.001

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
            mono = mono[: len(audio)].copy()
            # These graph boundary impulses stand far above the adjacent
            # signal. Remove only detected outlier neighborhoods, so speech
            # that legitimately starts or ends near a file boundary is retained.
            guard_samples = min(
                len(mono),
                round(self._BOUNDARY_TRANSIENT_SECONDS * int(sample_rate)),
            )
            if guard_samples > 0 and len(mono) > guard_samples * 2:
                outlier_pad = max(
                    1,
                    round(
                        self._BOUNDARY_OUTLIER_PAD_SECONDS * int(sample_rate)
                    ),
                )

                _suppress_boundary_outliers(
                    mono[:guard_samples],
                    mono[guard_samples : min(len(mono), guard_samples * 16)],
                    outlier_pad,
                )
                _suppress_boundary_outliers(
                    mono[-guard_samples:],
                    mono[max(0, len(mono) - guard_samples * 16) : -guard_samples],
                    outlier_pad,
                )
            result.append(np.ascontiguousarray(mono, dtype=np.float32))
        return result[0], result[1]
