"""Optional SepFormer-Libri3Mix blind separation adapter."""

from __future__ import annotations

import threading
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..errors import ModelError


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
