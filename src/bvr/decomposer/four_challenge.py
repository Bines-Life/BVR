"""从三条已通过的语音轨中核实混在两轨里的同一位额外说话人。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .._audio_clock import finite_real
from ..audio import normalize_level
from ..timeline import merge_intervals
from .context import _DecomposerContext
from .four_activity import explains, supports_activity
from .four_dialogue import recover_four
from .guide_coverage import accounted_speech
from .music_first_turns import _signal_residual_ratio
from .protected_anchor import protect_anchor
from .recursive_four import affinity
from .sung_evidence import consistent_role
from .types import _SpeechCandidate


def _local_overlap(
    before: np.ndarray, own: np.ndarray, extra: np.ndarray, rate: int
) -> bool:
    """在两个不重叠的 80 ms 同响窗中，移除本人后仍能听见同一额外声源。"""
    width = round(0.08 * rate)
    end = len(before) - width
    starts = np.r_[np.arange(0, end, width // 2), end]
    waves = np.stack([before, own, extra]).astype(float)
    shared = np.full((len(starts), width), np.inf)
    supported = np.ones(len(starts), dtype=bool)
    # 原波形和去直流版本逐点取较小功率，不能靠交替发声或成对偏置凑出同响。
    for group in (waves, waves - waves.mean(axis=1, keepdims=True)):
        prior, current, new = np.lib.stride_tricks.sliding_window_view(
            group, width, axis=1
        )[:, starts]
        for v in (prior, current, new):
            energy = v * v
            peak = energy.sum(1).max()
            if not 0 < peak < np.inf:
                return False
            np.minimum(shared, energy / peak, out=shared)
        # 要求同向投影至少保留一半振幅，且这部分对残留有足够解释力。
        difference = prior - current
        dot = (difference * new).sum(1)
        power = (new * new).sum(1)
        supported &= dot >= 0.5 * power
        supported &= dot >= 0.5 * np.sqrt(power * (difference * difference).sum(1))
    hits = starts[supported & (shared.sum(1) > 0.01)]
    return bool(len(hits) and hits[-1] - hits[0] >= width)


def _anchor(before: np.ndarray, proposal: np.ndarray, rate: int) -> int | None:
    """保留一位独立说话人。另两人各自只能和新增声源发生显著混合。"""
    similarity = affinity(before, proposal)
    anchors = [
        i
        for i in range(3)
        if similarity[i, i] > 0.955
        and np.max(np.abs(np.delete(similarity[i], i))) < 0.13
        and _signal_residual_ratio(proposal[i], before[i]) < 0.30
    ]
    if len(anchors) != 1:
        return None
    anchor = anchors[0]
    # 同时拟合四个声音，排除因两人相似而在逐对比较时算重的能量。
    gains, _, rank, _ = np.linalg.lstsq(proposal.T, before.T, rcond=None)
    if rank != 4 or not np.isfinite(gains).all():
        return None
    mixed = [i for i in range(3) if i != anchor]
    if gains[3, mixed].sum() < 0.5:
        return None
    for i in mixed:
        if (
            gains[i, i] < 0.5
            or gains[i, i] <= gains[3, i]
            or gains[3, i] <= 0.13
            or np.max(np.abs(np.delete(gains[:3, i], i))) >= 0.13
            or not _local_overlap(before[i], proposal[i], proposal[3], rate)
        ):
            return None
    return anchor


def challenge_four(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    accepted: list[_SpeechCandidate],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """额外的四人结果还须解释已通过的三人结果，保留可靠的原声和顺序。"""
    attempt = recover_four(engine, x, old, local_only=True)
    if attempt is None:
        return None
    rate = engine.sample_rate
    proposed, _ = attempt
    before = np.stack([c.audio for c in accepted])
    anchor = _anchor(before, np.stack([c.audio for c in proposed]), rate)
    if anchor is None:
        return None
    protected = protect_anchor(
        before[anchor], proposed[anchor].audio, rate=rate, fade_ms=engine.config.fade_ms
    )
    if protected is None:
        return None

    result = []
    for i, c in enumerate(proposed):
        audio = protected if i == anchor else c.audio
        spans = [(lo, hi) for lo, hi, _ in c.clips]
        if i == anchor:
            # 只保留已验证的同人片段，不能把旧混合轨回填到任一单人轨。
            spans = merge_intervals(
                [*spans, *((lo, hi) for lo, hi, _ in accepted[i].clips)]
            )
            if not consistent_role(engine, audio, "speech", strict=True):
                return None
        score = finite_real(
            engine._speech_probability(normalize_level(audio)), "speech confidence"
        )
        if not engine.config.semantic_speech_threshold <= score <= 1:
            return None
        # 原 _analyze_candidate 的声纹取自尚未恢复起止音的 VAD 选区。
        result.append(
            replace(
                c,
                audio=audio,
                origins=(*c.origins, "mono:protected_anchor")
                if i == anchor
                else c.origins,
                embedding=engine._embed_track(audio, spans),
                clips=tuple((lo, hi, score) for lo, hi in spans),
                confidence=score,
            )
        )
    actual = np.stack([c.audio for c in result])
    zero = np.zeros_like(x)
    if (
        _anchor(before, actual, rate) != anchor
        or not explains(x, actual, rate)
        or not accounted_speech(old, result, zero, zero, rate)
        or not supports_activity(engine, x, result, strict=True)
    ):
        return None
    # 前三路仍属于原来的三人，新增路不能替代任何一位。
    scores = affinity(
        np.stack([c.embedding for c in accepted]),
        np.stack([c.embedding for c in result]),
    )
    for i, guide in enumerate(accepted):
        current = scores[i, i]
        rival = max(np.delete(scores[i], i).max(), np.delete(scores[:, i], i).max())
        if (
            not np.isfinite(current - rival)
            or current <= rival
            or current < engine._engine_config.match_threshold
            or not engine._match_passes_consistency(current, current - rival)
            or not accounted_speech([guide], [result[i], result[3]], zero, zero, rate)
        ):
            return None
    return result, x - actual.sum(0)
