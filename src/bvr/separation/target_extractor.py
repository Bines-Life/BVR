"""VoxLock 目标说话人提取适配器喵。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

from ..errors import ModelError


class TargetSpeakerExtractor:
    """VoxLock 目标说话人人声隔离喵。

    给了参考样本就保留该声线、压掉其它说话人和背景声；没给参考时，VoxLock 会把前 15 秒里
    最响的 3 秒登记为提取目标。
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
        """校验两个模型文件后预先构建自动登记用的 denoiser，省得每次调用都重建。"""
        self.enroll_model = Path(enroll_model)
        self.chunk_model = Path(chunk_model)
        if not self.enroll_model.is_file() or not self.chunk_model.is_file():
            raise ModelError("VoxLock 模型文件缺失")
        self.num_threads = int(num_threads)
        self.provider = provider
        self._auto = self._build("")

    def _build(self, voice_sample: str):
        """按给定参考声纹路径构建一个 `OfflineSpeechDenoiser`；传空串表示让模型自动登记。"""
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
        """提取目标说话人，返回与输入等长的 float32 波形；空输入原样返回，空参考声纹抛 `ValueError`。

        有 `reference` 时先落成临时 wav 再重建 denoiser，因为模型只认文件路径形式的声纹喵。
        """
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
            # 临时目录用完自动清理，声纹文件不落盘常驻。
            with tempfile.TemporaryDirectory(prefix="bvr-voxlock-") as directory:
                reference_path = Path(directory) / "reference.wav"
                sf.write(reference_path, ref, self.sample_rate, subtype="FLOAT")
                denoiser = self._build(str(reference_path))
                output = denoiser.run(audio.tolist(), self.sample_rate)
        result = np.asarray(output.samples, dtype=np.float32)
        # denoiser 输出长度可能和输入差几个点，补齐或裁齐到输入长度。
        if len(result) < len(audio):
            result = np.pad(result, (0, len(audio) - len(result)))
        return np.ascontiguousarray(result[: len(audio)], dtype=np.float32)
