"""调用者已经确认单人时，直接由 Silero 划分语音和背景。"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft

from .._pitch import has_varying_pitch
from ..timeline import merge_intervals
from .config import DecompositionConfig

ORIGIN = "silero:single_speaker"


def requested(cfg: DecompositionConfig) -> bool:
    # 不能用未安装可选依赖或只设置人数上限推断宿主只想要单人语音。
    return (
        cfg.single == "speech"
        and cfg.num_speakers == 1
        and not cfg.enable_diarization
        and not cfg.enable_target_extraction
        and not cfg.enable_blind_speaker_separation
        and not cfg.gallery_guided
        and not cfg.continuous_sepformer_stems
        and not cfg.refine_crowded_speech
        and not cfg.cinematic_vocals
        and not cfg.recover_dialogue_gaps
    )


def _steady_noise(audio: np.ndarray, rate: int) -> bool:
    """只排除持续窄带嗡声。保护短命令以及变调的低通话音。"""
    if len(audio) < rate:
        return False
    width = rate // 25
    window = np.hanning(width)
    # 每次至多分析一秒。尾窗对齐末端，短词不能因跨窗而漏检。
    for start in range(0, len(audio), rate // 2):
        part = audio[min(start, len(audio) - rate) :][:rate]
        frames = np.lib.stride_tricks.sliding_window_view(part, width)[:: width // 2]
        power = np.abs(rfft(frames * window, axis=1)) ** 2
        total = power.sum(axis=1)
        active = power[total >= 0.01 * total.max()]
        # 40 ms 帧的频点间距为 25 Hz。仅当 1.6–3.5 kHz 上频带比低频
        # 弱至少 20 dB 且峰值不及中位值两倍时，才检查是否缺少变调。
        high = active[:, 64:140].sum(axis=1)
        low = active[:, :64].sum(axis=1)
        if high.max() >= 0.01 * low.max() or high.max() >= 2 * np.median(high):
            return False
        # 窄带电话语音的高频部分也可能只剩白噪。400–1600 Hz 的
        # 任一活跃帧有集中谱峰，或半秒内有变调，就保留这条候选。
        middle = active[:, 16:64]
        if np.any(middle.max(axis=1) * 3 >= middle.sum(axis=1)):
            return False
        for offset in (0, rate // 4, rate // 2):
            local = part[offset : offset + rate // 2]
            if has_varying_pitch(local, float(np.max(np.abs(local))), rate):
                return False
        if start + rate >= len(audio):
            break
    return True


def speech_intervals(
    audio: np.ndarray,
    rate: int,
    intervals: list[tuple[float, float]],
    cfg: DecompositionConfig,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """分别返回计时与声纹所用的 VAD 区间和渲染所用的扩边区间。"""
    duration = len(audio) / rate
    edge = min(cfg.diarization_boundary_padding_seconds, 0.20)
    kept = []
    padded = []
    for i, (a, b) in enumerate(intervals):
        if _steady_noise(audio[round(a * rate) : round(b * rate)], rate):
            continue
        kept.append((a, b))
        # 在相邻原始区间处停止，扩边不会把刚剔除的噪声重新带回语音。
        left = intervals[i - 1][1] if i else 0.0
        right = intervals[i + 1][0] if i + 1 < len(intervals) else duration
        padded.append((max(left, a - edge), min(right, b + edge)))
    core = merge_intervals(kept, max_gap_seconds=0.10)
    return core, merge_intervals([*core, *padded])
