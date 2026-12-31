"""可选的 SepFormer-Libri3Mix 盲源分离适配器喵。"""

from __future__ import annotations

import threading
from itertools import permutations
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..errors import ModelError


def _align_overlap(
    previous: tuple[np.ndarray, ...], current: tuple[np.ndarray, ...], overlap: int
) -> tuple[np.ndarray, ...]:
    """先在两块共享的原始采样上确认同源，再按上一块的顺序交叉淡化。"""
    if overlap <= 1:
        return current
    left = np.stack([a[-overlap:] for a in previous]).astype(np.float64)
    right = np.stack([a[:overlap] for a in current]).astype(np.float64)
    left -= left.mean(axis=1, keepdims=True)
    right -= right.mean(axis=1, keepdims=True)
    # 归一化互能量同时约束相关性与增益，避免把另一条轨的微弱串音当成同源。
    power = (left * left).sum(axis=1)[:, None] + (right * right).sum(axis=1)
    agreement = 2 * (left @ right.T) / np.maximum(power, 1e-12)
    # 空槽、底噪或两个掩码几乎并列时不投票。只对互为唯一最佳的源锁定槽位。
    matched = {}
    for i, row in enumerate(agreement):
        j = int(np.argmax(row))
        if power[i, j] < 0.005 * power.max() or row[j] < 0.55:
            continue
        rival = max(np.delete(row, j).max(), np.delete(agreement[:, j], i).max())
        if row[j] - rival >= 0.12:
            matched[i] = j
    if not matched:
        return current
    # 三路最多六种排列。只看到一个共同说话人时，尽量让无证据的其他槽位保持原序。
    ids = range(len(current))
    order = max(
        (p for p in permutations(ids) if all(p[i] == j for i, j in matched.items())),
        key=lambda p: sum(i == p[i] for i in ids),
    )
    return tuple(current[j] for j in order)


class SepFormerSeparator:
    """可选的 SpeechBrain SepFormer-Libri3Mix 盲分离器喵。

    预训练模型吃 8 kHz 单声道音频，固定吐出三路说话人。输出会转回 BVR 的 16 kHz 分析采样率，
    并精确对齐到输入长度。Torch/SpeechBrain 延迟导入，核心包才能保持只依赖 ONNX 的轻量安装。
    """

    sample_rate = 16000
    model_sample_rate = 8000
    num_sources = 3
    # 单次模型推理的输入上限；超过后按 8 秒窗口重叠拼接，避免激活内存随音频长度增长喵。
    _MAX_DIRECT_SECONDS = 10.0
    _CHUNK_SECONDS = 8.0
    _CHUNK_OVERLAP_SECONDS = 2.0

    def __init__(self, model_dir: Path | str, *, device: str = "cpu"):
        """在指定设备加载模型；除 Torch 分离前端外，不改变其他推理后端。"""
        import torch
        from speechbrain.inference.separation import SepformerSeparation

        if device not in ("cpu", "mps") or (
            device == "mps" and not torch.backends.mps.is_available()
        ):
            raise ModelError(f"SepFormer 设备不可用：{device}")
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
                run_opts={"device": device},
            )
        except Exception as exc:
            raise ModelError(f"无法加载 SepFormer 模型：{exc}") from exc
        self._lock = threading.RLock()

    def separate(self, samples: np.ndarray) -> tuple[np.ndarray, ...]:
        """对 16 kHz 单声道波形做三路盲分离，返回三个与输入等长且同采样率的数组。"""
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if len(audio) == 0:
            return tuple(np.zeros(0, dtype=np.float32) for _ in range(self.num_sources))
        max_direct = max(1, round(self._MAX_DIRECT_SECONDS * self.sample_rate))
        if len(audio) <= max_direct:
            return self._separate_direct(audio)
        return self._separate_chunked(audio)

    def separate_bounded(
        self, samples: np.ndarray, *, max_seconds: float
    ) -> tuple[np.ndarray, ...]:
        """按调用方指定的单次时长上限分离，供局部验证路径主动压低峰值内存喵。"""
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if len(audio) == 0:
            return tuple(np.zeros(0, dtype=np.float32) for _ in range(self.num_sources))
        limit = max(1, round(max_seconds * self.sample_rate))
        if len(audio) <= limit:
            return self._separate_direct(audio)
        return self._separate_chunked(audio, chunk_samples=limit)

    @staticmethod
    def _crossfade_ramp(length: int, *, rising: bool) -> np.ndarray:
        """返回两端为 0 的余弦交叉淡化曲线喵。"""
        if length <= 0:
            return np.ones(0, dtype=np.float32)
        if length == 1:
            return np.ones(1, dtype=np.float32)
        phase = np.linspace(0.0, np.pi, length, dtype=np.float32)
        ramp = 0.5 - 0.5 * np.cos(phase)
        return np.ascontiguousarray(ramp if rising else ramp[::-1], dtype=np.float32)

    def _separate_direct(self, audio: np.ndarray) -> tuple[np.ndarray, ...]:
        """对不超过单次上限的连续片段直接跑一次 SepFormer 喵。"""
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

    def _separate_chunked(
        self, audio: np.ndarray, *, chunk_samples: int | None = None
    ) -> tuple[np.ndarray, ...]:
        """把长音频切成重叠块逐块分离，再按交叉淡化权重拼回完整长度喵。"""
        if chunk_samples is None:
            chunk_samples = max(1, round(self._CHUNK_SECONDS * self.sample_rate))
        overlap_samples = min(
            max(1, chunk_samples - 1),
            max(1, round(self._CHUNK_OVERLAP_SECONDS * self.sample_rate)),
        )
        chunks: list[tuple[int, int]] = []
        start = 0
        while start < len(audio):
            end = min(len(audio), start + chunk_samples)
            chunks.append((start, end))
            if end == len(audio):
                break
            start = end - overlap_samples
        sums = [np.zeros(len(audio), dtype=np.float32) for _ in range(self.num_sources)]
        weights = np.zeros(len(audio), dtype=np.float32)
        previous: tuple[np.ndarray, ...] = ()
        for index, (start, end) in enumerate(chunks):
            stems = self._separate_direct(audio[start:end])
            if len(stems) != self.num_sources:
                raise ModelError(
                    f"SepFormer 输出通道数异常：期望 {self.num_sources}，实际 {len(stems)}"
                )
            weight = np.ones(end - start, dtype=np.float32)
            if index > 0:
                overlap = min(len(weight), chunks[index - 1][1] - start)
                if overlap > 0:
                    stems = _align_overlap(previous, stems, overlap)
                    weight[:overlap] *= self._crossfade_ramp(overlap, rising=True)
            previous = stems
            if index + 1 < len(chunks):
                overlap = min(len(weight), end - chunks[index + 1][0])
                if overlap > 0:
                    weight[-overlap:] *= self._crossfade_ramp(overlap, rising=False)
            for stem, accumulator in zip(stems, sums, strict=True):
                accumulator[start:end] += stem * weight
            weights[start:end] += weight
        valid = weights > 1e-8
        for accumulator in sums:
            np.divide(accumulator, weights, out=accumulator, where=valid)
        return tuple(sums)
