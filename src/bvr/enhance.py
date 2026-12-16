"""Optional neural speech enhancement through sherpa-onnx GTCRN."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import sherpa_onnx

from .config import EngineConfig
from .errors import ModelError


class GtcrnDenoiser:
    def __init__(self, model_path: Path | str, config: EngineConfig):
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
        self.sample_rate = int(self._denoiser.sample_rate)
        self._lock = threading.RLock()

    def denoise(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        if sample_rate != self.sample_rate:
            raise ValueError(f"GTCRN 需要 {self.sample_rate} Hz，收到 {sample_rate} Hz")
        with self._lock:
            result = self._denoiser.run(
                np.ascontiguousarray(samples, dtype=np.float32).tolist(),
                int(sample_rate),
            )
        return np.ascontiguousarray(result.samples, dtype=np.float32)
