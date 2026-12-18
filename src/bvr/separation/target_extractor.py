"""VoxLock target-speaker extraction adapter."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

from ..errors import ModelError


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
