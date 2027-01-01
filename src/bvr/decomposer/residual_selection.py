"""两人上限下，复核被低频残余挤掉的原始分离候选。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .._pitch import pitch_periods
from ..audio import normalize_level
from ..errors import BvrError
from .context import _DecomposerContext
from .types import _ConventionalState, _SpeechCandidate


def _window_power(x: np.ndarray, width: int) -> np.ndarray:
    """逐采样滑动，短音节跨窗或落在最后一帧也可否决替换。"""
    total = np.cumsum(np.r_[0.0, x.astype(np.float64) ** 2])
    return (total[width:] - total[:-width]) / width


def _periodic_speech_band(y: np.ndarray, rate: int, floor: float) -> bool:
    """复核低频漂移之下的周期成分，保护被主声掩盖的短元音。"""
    width = round(0.08 * rate)
    # 按 70 至 400 Hz 的基音周期检查重叠段自相关。
    lags = np.arange(round(rate / 400), round(rate / 70) + 1)
    last = len(y) - width
    for start in (*range(0, last, round(0.01 * rate)), last):
        frame = y[start : start + width]
        if frame @ frame < width * floor:
            continue
        power = np.cumsum(np.r_[0.0, frame**2])
        norm = power[-1] - power[lags] + power[-1 - lags]
        corr = np.correlate(frame, frame, "full")[width - 1 + lags]
        if np.any(2 * corr > (2 / 3) * norm):
            return True
    return False


def _has_voiced_sound(audio: np.ndarray, rate: int, floor: float) -> bool:
    def filtered(low: int, high: int) -> np.ndarray:
        band = butter(4, (low, high), fs=rate, btype="bandpass", output="sos")
        return sosfiltfilt(band, audio)

    # 电话语音带向下检查 20 dB。在 1–3 kHz 额外保留更轻的谐波，
    # 防止低音掩盖高处的共振峰。
    if _periodic_speech_band(filtered(300, 3400), rate, 0.01 * floor):
        return True
    harmonics = filtered(1000, 3000)
    quiet = 0.0001 * floor
    if _periodic_speech_band(harmonics, rate, quiet):
        return True
    # 快速变调会削弱长窗相关。40 ms 短窗内，基音和高次谐波同时
    # 支持同一周期即可保护弱音节，单频嗡声不能单独作为这项证据。
    fundamental = filtered(75, 400)
    width = round(0.04 * rate)
    last = len(audio) - width
    # 步长不超过最短候选周期，减少短音节起点与网格错开导致的漏检。
    for start in (*range(0, last, rate // 500), last):
        part = slice(start, start + width)
        high = pitch_periods(harmonics[part], rate, width * quiet)
        if high is None:
            continue
        low = pitch_periods(fundamental[part], rate, width * quiet)
        if low is not None and np.minimum(low, high).max() >= 0.5:
            return True
    return False


def _only_rumble(
    engine: _DecomposerContext,
    peel: np.ndarray,
    filtered: np.ndarray,
) -> bool:
    # 只在九成以上功率集中于 50 Hz 以下时复核。滤波仅用于分析，
    # 低音色的谐波和齿音仍须通过局部保护，输出波形保持原样。
    # 恒定直流偏置不计入低频证据，避免它掩盖真实的弱声。
    power = float(np.var(peel, dtype=np.float64))
    if not (power > 0 and np.mean(filtered**2) < 0.10 * power):
        return False
    floor = 10 ** (min(engine.config.min_track_rms_dbfs, -40.0) / 10)
    rate = engine.sample_rate
    if np.max(_window_power(filtered, round(0.25 * rate))) >= floor:
        return False
    # 对有声频带占主导的短片段，额外保护比成轨门槛低 10 dB 的弱声。
    width = round(0.08 * rate)
    short = _window_power(filtered, width)
    audible = (short >= 0.1 * floor) & (short >= 0.5 * _window_power(peel, width))
    # 低频过零点也可能使单个短窗的占比骤升，要求相隔一帧仍成立。
    # 边界处无法向两侧扩窗，首尾各自即可阻止替换。
    step = round(0.02 * rate)
    if audible[0] or audible[-1] or np.any(audible[step:] & audible[:-step]):
        return False
    if _has_voiced_sound(peel, rate, floor):
        return False
    # 高通后仍可听的局部须无明确语音，即使恰好与主轨同时发言。
    window = rate // 2
    last = len(filtered) - window
    for start in (*range(0, last, window // 2), last):
        if np.max(
            short[start : start + window - width + 1]
        ) >= 0.1 * floor and not _no_speech(engine, filtered[start : start + window]):
            return False
    return True


def _no_speech(engine: _DecomposerContext, samples: np.ndarray) -> bool:
    if engine._semantic is None:
        return False
    result = engine._semantic.assess(normalize_level(samples), engine.sample_rate)
    return bool(
        result is not None
        and result.speech_events
        and 0 <= result.speech_probability < engine.config.semantic_speech_threshold
    )


def _distinct_pair(
    engine: _DecomposerContext,
    prototypes: dict[int, np.ndarray],
    first: _SpeechCandidate,
    second: _SpeechCandidate,
) -> bool:
    # 只与原始 diarization 原型核对。后补候选会为自己创建同向原型。
    views = []
    for c in (first, second):
        match = engine._match_prototypes(c.embedding, prototypes)
        if match is None or match[0] != c.cluster_id:
            return False
        best = match[1]
        if (
            best.margin is None
            or not np.isfinite([best.similarity, best.margin]).all()
            or not engine._match_passes_consistency(best.similarity, best.margin)
        ):
            return False
        pair = engine._stem_identity_views(c)
        if pair is None or not np.isfinite(pair).all():
            return False
        views.append(pair)
    cfg = engine._engine_config
    if np.max(views[0] @ views[1].T) + cfg.match_margin >= cfg.match_threshold:
        return False
    # 还要排除反相副本及短时延回声。
    a, b = first.audio, second.audio
    if abs(a @ b) >= 0.20 * np.linalg.norm(a) * np.linalg.norm(b):
        return False
    return bool(
        engine._lagged_waveform_correlation(
            a, b, engine.sample_rate, min_lag_seconds=0.0
        )
        < 0.20
    )


def recover_displaced_speaker(
    engine: _DecomposerContext,
    state: _ConventionalState,
    chosen: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """只有两个独立原型、恰好两席且原始候选被纯盲剥离挤出时，才复核原排序。"""
    cfg = engine.config
    if cfg.max_speakers != 2 or cfg.num_speakers != -1 or len(chosen) != 2:
        return None
    ids = state.diarization_cluster_ids
    if (
        len(state.candidates) <= 2
        or cfg.gallery_guided
        or engine._semantic is None
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_crosstalk_gating
        or state.estimated_target != 2
        or len(ids) != 2
        or len(state.mixture_scaled) < engine.sample_rate
    ):
        return None

    def original(c: _SpeechCandidate) -> bool:
        return (
            c.origins == ("sepformer:sepformer_3mix",)
            and c.cluster_id in ids
            and any(c is seed for seed in state.frontend_candidates)
        )

    first, peel = chosen
    if not original(first):
        first, peel = peel, first
    if (
        not original(first)
        or peel.origins != ("voxlock:blind_peel",)
        or peel.cluster_id in ids
        or peel.cluster_similarity is not None
        or peel.speaker_id is not None
        or peel.identity_ambiguous
    ):
        return None

    try:
        sos = butter(4, 50, fs=engine.sample_rate, btype="highpass", output="sos")
        filtered = sosfiltfilt(sos, peel.audio)
        if not _only_rumble(engine, peel.audio, filtered):
            return None
        prototypes = {i: state.prototypes[i] for i in ids if i in state.prototypes}
        if len(prototypes) != 2:
            return None
        # 入选者以外的有效声能必须能被原候选直接解释。只比较原始增益，
        # 避免把极小噪声放大拟合，或把同一话轮的碎片当作完整第二人。
        rest = sosfiltfilt(sos, state.mixture_scaled - first.audio)
        power = float(rest @ rest)
        matches = []
        for c in state.candidates:
            if not (
                original(c)
                and c.cluster_id != first.cluster_id
                and c.cluster_id in state.covered_clusters
            ):
                continue
            error = rest - sosfiltfilt(sos, c.audio)
            if not (power > 0 and error @ error < 0.75 * power):
                continue
            if _distinct_pair(engine, prototypes, first, c):
                matches.append(c)
        if len(matches) != 1:
            return None

        second = matches[0]
        # 逐段保护只出现在 peel 上的轻声或插话。任何有效活动都保留旧结果。
        gap = np.asarray(filtered, dtype=np.float32)
        for c in (first, second):
            for start, end, _ in c.clips:
                gap[
                    round(start * engine.sample_rate) : round(end * engine.sample_rate)
                ] = 0
        if gap.any():
            speech = normalize_level(gap)
            if engine._segmenter.segments(speech, engine.sample_rate):
                return None
            if not _no_speech(engine, gap):
                return None
        restored = replace(
            second, origins=(*second.origins, "sepformer:residual_review")
        )
        return [first, restored]
    except (BvrError, ValueError, RuntimeError, OSError, FloatingPointError):
        return None
