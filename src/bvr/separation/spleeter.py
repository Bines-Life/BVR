"""Spleeter two-stem music separation adapter."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly

from ..errors import ModelError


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
                    round(self._BOUNDARY_OUTLIER_PAD_SECONDS * int(sample_rate)),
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
