"""可选的 SepFormer-Libri3Mix 盲源分离适配器喵。"""

from __future__ import annotations

import threading
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..errors import ModelError


class SepFormerSeparator:
    """可选的 SpeechBrain SepFormer-Libri3Mix 盲分离器喵。

    预训练模型吃 8 kHz 单声道音频，固定吐出三路说话人。输出会转回 BVR 的 16 kHz 分析采样率，
    并精确对齐到输入长度。Torch/SpeechBrain 延迟导入，核心包才能保持只依赖 ONNX 的轻量安装。
    """

    sample_rate = 16000
    model_sample_rate = 8000
    num_sources = 3

    def __init__(self, model_dir: Path | str):
        """校验模型文件齐全后加载 SpeechBrain 模型，固定在 CPU 上跑。"""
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
        """对 16 kHz 单声道波形做三路盲分离，返回三个与输入等长且同采样率的数组。"""
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if len(audio) == 0:
            return tuple(np.zeros(0, dtype=np.float32) for _ in range(self.num_sources))
        # 16 kHz 降到 8 kHz 送模型，用 gcd 约分得到最简重采样比。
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
            # 每一路单独升回 16 kHz。
            upsampled = resample_poly(
                output[:, source],
                self.sample_rate // gcd(self.model_sample_rate, self.sample_rate),
                self.model_sample_rate // gcd(self.model_sample_rate, self.sample_rate),
            ).astype(np.float32)
            # 重采样后长度可能差几个点，短了补零、长了裁掉，反正要和输入对齐。
            if len(upsampled) < len(audio):
                upsampled = np.pad(upsampled, (0, len(audio) - len(upsampled)))
            separated.append(
                np.ascontiguousarray(upsampled[: len(audio)], dtype=np.float32)
            )
        return tuple(separated)
