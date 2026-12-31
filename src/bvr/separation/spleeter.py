"""Spleeter 两轨音乐分离适配器喵，拆人声和伴奏。"""

from __future__ import annotations

from math import lcm
from pathlib import Path

import numpy as np
import sherpa_onnx

from ..audio import _resample, _sample_rate
from ..errors import AudioLoadError, ModelError


def _suppress_boundary_outliers(
    region: np.ndarray,
    neighbor: np.ndarray,
    outlier_pad: int,
) -> None:
    """原地把 `region` 里远超邻近信号水平的异常尖峰清零，连带其左右 `outlier_pad` 个点一起抹掉。

    阈值取邻域 95 分位幅度的 8 倍，且不低于 1.0，避免安静段落被误伤喵。
    """
    if len(region) == 0 or len(neighbor) == 0:
        return
    neighbor_scale = float(np.percentile(np.abs(neighbor), 95.0))
    threshold = max(1.0, 8.0 * neighbor_scale)
    outliers = np.flatnonzero(np.abs(region) > threshold)
    if outliers.size == 0:
        return
    mask = np.zeros(len(region), dtype=bool)
    for index in outliers:
        # 只清尖峰附近一小段，正常贴近边界的语音要保留。
        mask[
            max(0, int(index) - outlier_pad) : min(
                len(region),
                int(index) + outlier_pad + 1,
            )
        ] = True
    region[mask] = 0.0


class SpleeterSeparator:
    """Spleeter 两轨 ONNX 分离，输出人声与伴奏喵。

    ONNX Spleeter 图会在每条输出 stem 的两端冒出很大的脉冲。这里用短保护区定位这些
    图边界伪影，只清掉它们紧邻的范围，真正需要的音频还是留着。
    """

    # 两端保护区长度 32 ms，图边界脉冲就落在这段里。
    _BOUNDARY_TRANSIENT_SECONDS = 0.032
    # 每个异常点向两侧各扩 1 ms 一起清零。
    _BOUNDARY_OUTLIER_PAD_SECONDS = 0.001
    # 长音频按 60 秒分块、相邻块重叠 2 秒再交叉淡化，避免整段频谱驻留内存喵。
    # 60 秒以内的素材保持单次推理，短音频的结果和分块前完全一致。
    _MAX_CHUNK_SECONDS = 60.0
    _CHUNK_OVERLAP_SECONDS = 2.0

    def __init__(
        self,
        vocals_model: Path | str,
        accompaniment_model: Path | str,
        *,
        num_threads: int = 2,
        provider: str = "cpu",
    ):
        """校验两个模型文件存在后构建 sherpa-onnx 的 Spleeter 离线源分离器。"""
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
        """分离单声道波形，返回 `(人声, 伴奏)`，两者都与输入等长同采样率；空输入直接复制两份空数组。"""
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if len(audio) == 0:
            return audio.copy(), audio.copy()
        sample_rate = _sample_rate(sample_rate)
        chunk_samples = max(1, round(self._MAX_CHUNK_SECONDS * sample_rate))
        if len(audio) <= chunk_samples:
            return self._separate_chunk(audio, sample_rate)
        return self._separate_chunked(audio, sample_rate, chunk_samples)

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

    def _separate_chunk(
        self, audio: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """对单个连续片段跑一次 Spleeter，并完成声道合并、重采样和边界脉冲清理喵。"""
        # 锁定的 Spleeter 模型使用 44.1 kHz。原生转换时钟溢出时会静默输出全零。
        rate, signal = sample_rate, audio
        if lcm(sample_rate, 44100) > np.iinfo(np.int32).max:
            rate, signal = 44100, _resample(audio, sample_rate, 44100)
        stereo = np.stack([signal, signal])
        output = self._separator.process(samples=stereo, sample_rate=rate)
        if len(output.stems) != 2:
            raise ModelError(f"Spleeter 应返回 2 条 stem，实际返回 {len(output.stems)}")
        try:
            output_rate = _sample_rate(output.sample_rate)
        except AudioLoadError as exc:
            raise ModelError("Spleeter 返回了无效采样率") from exc
        result = []
        for stem in output.stems:
            # 先校验模型输出，避免将空轨补成静音或把非有限数送入拟合与回混。
            channels = np.asarray(stem.data, dtype=np.float32)
            if (
                channels.ndim != 2
                or channels.shape[0] not in (1, 2)
                or not channels.size
            ):
                raise ModelError("Spleeter 返回了无效声道或空波形")
            mono = np.mean(channels, axis=0)
            if output_rate != sample_rate:
                mono = _resample(mono, output_rate, sample_rate)
            if not np.isfinite(mono).all():
                raise ModelError("Spleeter 返回了非有限波形")
            if len(mono) < len(audio):
                mono = np.pad(mono, (0, len(audio) - len(mono)))
            mono = mono[: len(audio)].copy()
            # 这些图边界脉冲远高于相邻信号。只清检测出的异常点邻域，
            # 贴着文件边界正常起止的语音就能保住喵。
            guard_samples = min(
                len(mono),
                round(self._BOUNDARY_TRANSIENT_SECONDS * int(sample_rate)),
            )
            # 太短的音频两端保护区会重叠，这种情况干脆不做处理。
            if guard_samples > 0 and len(mono) > guard_samples * 2:
                outlier_pad = max(
                    1,
                    round(self._BOUNDARY_OUTLIER_PAD_SECONDS * int(sample_rate)),
                )

                # 邻域取保护区之后最多 16 倍保护区长度的片段，用它的幅度水平来判断异常。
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

    def _separate_chunked(
        self, audio: np.ndarray, sample_rate: int, chunk_samples: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """把长音频切成重叠块逐块分离，再按交叉淡化权重拼回完整长度喵。"""
        overlap_samples = min(
            max(1, chunk_samples - 1),
            max(1, round(self._CHUNK_OVERLAP_SECONDS * sample_rate)),
        )
        # 固定重叠步进，最后一块按剩余长度收短，避免尾块整段重复计算喵。
        chunks: list[tuple[int, int]] = []
        start = 0
        while start < len(audio):
            end = min(len(audio), start + chunk_samples)
            chunks.append((start, end))
            if end == len(audio):
                break
            start = end - overlap_samples
        vocals = np.zeros(len(audio), dtype=np.float32)
        accompaniment = np.zeros(len(audio), dtype=np.float32)
        weights = np.zeros(len(audio), dtype=np.float32)
        for index, (start, end) in enumerate(chunks):
            chunk_vocals, chunk_accompaniment = self._separate_chunk(
                audio[start:end], sample_rate
            )
            weight = np.ones(end - start, dtype=np.float32)
            if index > 0:
                overlap = min(len(weight), chunks[index - 1][1] - start)
                if overlap > 0:
                    weight[:overlap] *= self._crossfade_ramp(overlap, rising=True)
            if index + 1 < len(chunks):
                overlap = min(len(weight), end - chunks[index + 1][0])
                if overlap > 0:
                    weight[-overlap:] *= self._crossfade_ramp(overlap, rising=False)
            vocals[start:end] += chunk_vocals * weight
            accompaniment[start:end] += chunk_accompaniment * weight
            weights[start:end] += weight
        np.divide(vocals, weights, out=vocals, where=weights > 1e-8)
        np.divide(accompaniment, weights, out=accompaniment, where=weights > 1e-8)
        return vocals, accompaniment
