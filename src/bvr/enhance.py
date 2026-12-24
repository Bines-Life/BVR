"""通过 sherpa-onnx GTCRN 做可选的神经语音增强喵。"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import sherpa_onnx

from .config import EngineConfig
from .errors import ModelError


class GtcrnDenoiser:
    """封装 GTCRN 离线降噪模型，按模型自身采样率做整段去噪喵。"""

    def __init__(self, model_path: Path | str, config: EngineConfig):
        """加载 GTCRN ONNX 模型并校验配置，内部用可重入锁串行推理喵。"""
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelError(f"GTCRN 模型不存在：{self.model_path}")
        denoiser_config = sherpa_onnx.OfflineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                    model=str(self.model_path)
                ),
                num_threads=config.num_threads,
                provider=config.provider,
                debug=False,
            )
        )
        if not denoiser_config.validate():
            raise ModelError("GTCRN 配置无效")
        self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(denoiser_config)
        # 模型只接受它自己声明的采样率，调用方传错就直接拒绝。
        self.sample_rate = int(self._denoiser.sample_rate)
        self._lock = threading.RLock()

    def denoise(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """对整段音频降噪并返回连续 float32 数组，采样率不符会报错喵。"""
        if sample_rate != self.sample_rate:
            raise ValueError(f"GTCRN 需要 {self.sample_rate} Hz，收到 {sample_rate} Hz")
        with self._lock:
            result = self._denoiser.run(
                np.ascontiguousarray(samples, dtype=np.float32).tolist(),
                int(sample_rate),
            )
        return np.ascontiguousarray(result.samples, dtype=np.float32)
