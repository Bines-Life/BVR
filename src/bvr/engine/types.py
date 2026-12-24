"""声纹分析的内部值类型（窗口/区域/分析中间结果）与质量、电平辅助函数喵。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..types import AnalysisReport, RegionReport
from ..vad import SpeechSegment


@dataclass(frozen=True)
class _WindowInternal:
    """单个嵌入窗口的内部记录：时间范围、embedding 和聚合权重喵。"""

    start_seconds: float
    end_seconds: float
    embedding: np.ndarray
    weight: float


@dataclass(frozen=True)
class _RegionInternal:
    """单个 VAD 区域的内部记录，带可选的区域级 embedding 和窗口明细喵。"""

    report: RegionReport
    embedding: np.ndarray | None
    windows: tuple[_WindowInternal, ...]


@dataclass(frozen=True)
class _AnalysisInternal:
    """一次分析的完整内部结果：公开报告、整体嵌入、窗口/区域明细与一致性喵。"""

    report: AnalysisReport
    embedding: np.ndarray | None
    windows: tuple[_WindowInternal, ...]
    regions: tuple[_RegionInternal, ...]
    consistency: float
    # 仅在全上下文嵌入且未降噪时计算，用来识别“持续底噪压低动态”的情况。
    full_context_level_range_db: float | None = None


def _speech_level_range_db(
    samples: np.ndarray, segments: Sequence[SpeechSegment], sample_rate: int
) -> float | None:
    """统计语音段内 10%–90% 分位功率差（dB），静音间隔不计入喵。"""
    # 帧长固定 20ms（1/50 秒），只统计语音段内部的帧功率。
    frame_size = sample_rate // 50
    powers = []
    for segment in segments:
        audio = samples[segment.start_sample : segment.end_sample]
        count = len(audio) // frame_size
        if count:
            # 丢掉不足一帧的尾巴，避免 reshape 报错。
            frames = audio[: count * frame_size].reshape(count, frame_size)
            powers.append(np.mean(np.square(frames, dtype=np.float64), axis=1))
    if not powers:
        return None
    power = np.concatenate(powers)
    # 全零帧会把分位数拉到 0，先过滤掉。
    positive = power[power > 0.0]
    # 样本太少时分位数没有意义，干脆返回 None。
    if len(positive) < 10:
        return None
    low, high = np.percentile(positive, [10, 90])
    return float(10.0 * np.log10(high / low))


def _clip_unit(value: float) -> float:
    """把数值裁到 [0, 1] 区间，质量分统一走这个喵。"""
    return float(np.clip(value, 0.0, 1.0))


def _estimate_snr_db(
    samples: np.ndarray,
    segments: Sequence[SpeechSegment],
    sample_rate: int,
) -> float | None:
    """用 VAD 语音段与其余部分分别估计信号/噪声功率，返回裁剪后的 SNR（dB）喵。"""
    if not segments or len(samples) == 0:
        return None
    # 先构造语音掩码，掩码外的样本当作噪声样本。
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
    # 噪声几乎为零说明是数字静音，直接给上限 60 dB。
    if noise_power <= 1e-14:
        return 60.0
    # 语音功率要先减掉噪声底；再设下限防止出现负信号功率或除零。
    signal_power = max(speech_power - noise_power, speech_power * 0.05, 1e-14)
    return float(np.clip(10.0 * np.log10(signal_power / noise_power), -20.0, 60.0))


def _region_quality(
    used_seconds: float,
    speech_probability: float,
    residual_interference: float,
    *,
    denoised: bool,
) -> float:
    """组合语音概率、残留干扰和有效时长得到 0–1 的区域质量分喵。"""
    # 有效时长超过 2 秒就封顶，免得长片段靠时长刷分。
    duration_term = min(1.0, used_seconds / 2.0)
    score = (
        0.45 * _clip_unit(speech_probability)
        + 0.35 * (1.0 - _clip_unit(residual_interference))
        + 0.20 * duration_term
    )
    # 走过降噪的片段轻微打折，原声不扣分。
    if denoised:
        score *= 0.95
    return _clip_unit(score)
