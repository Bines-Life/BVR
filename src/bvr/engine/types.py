"""Internal value types and quality helpers for voiceprint analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..types import AnalysisReport, RegionReport
from ..vad import SpeechSegment


@dataclass(frozen=True)
class _WindowInternal:
    start_seconds: float
    end_seconds: float
    embedding: np.ndarray
    weight: float


@dataclass(frozen=True)
class _RegionInternal:
    report: RegionReport
    embedding: np.ndarray | None
    windows: tuple[_WindowInternal, ...]


@dataclass(frozen=True)
class _AnalysisInternal:
    report: AnalysisReport
    embedding: np.ndarray | None
    windows: tuple[_WindowInternal, ...]
    regions: tuple[_RegionInternal, ...]
    consistency: float


def _clip_unit(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _estimate_snr_db(
    samples: np.ndarray,
    segments: Sequence[SpeechSegment],
    sample_rate: int,
) -> float | None:
    if not segments or len(samples) == 0:
        return None
    mask = np.zeros(len(samples), dtype=bool)
    for segment in segments:
        mask[max(0, segment.start_sample) : min(len(samples), segment.end_sample)] = (
            True
        )
    speech = samples[mask]
    noise = samples[~mask]
    if len(speech) == 0 or len(noise) == 0:
        return None
    speech_power = float(np.mean(np.square(speech, dtype=np.float64)))
    noise_power = float(np.mean(np.square(noise, dtype=np.float64)))
    if noise_power <= 1e-14:
        return 60.0
    signal_power = max(speech_power - noise_power, speech_power * 0.05, 1e-14)
    return float(np.clip(10.0 * np.log10(signal_power / noise_power), -20.0, 60.0))


def _region_quality(
    used_seconds: float,
    speech_probability: float,
    residual_interference: float,
    *,
    denoised: bool,
) -> float:
    duration_term = min(1.0, used_seconds / 2.0)
    score = (
        0.45 * _clip_unit(speech_probability)
        + 0.35 * (1.0 - _clip_unit(residual_interference))
        + 0.20 * duration_term
    )
    if denoised:
        score *= 0.95
    return _clip_unit(score)
