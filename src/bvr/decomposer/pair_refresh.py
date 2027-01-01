"""复核常规盲分离漏掉的双人重叠片段。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .._audio_clock import finite_real
from ..audio import normalize_level
from ..timeline import merge_intervals
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .activity_evidence import confirms_activity
from .activity_identity import valid_embedding
from .audio_ops import _fade_regions
from .band_coverage import preserves_speech_bands
from .context import _DecomposerContext
from .extension_evidence import confirms_extensions
from .guide_coverage import accounted_speech, preserves_speech
from .independent_speech import ORIGIN
from .pair_spectrum import additions
from .program_windows import independent_dialogue
from .residual_windows import contains_two_voices
from .residual_witness import explains_mixture, unexplained_regions
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate

PAIR_ORIGIN = "sepformer:corroborated_pair"
_BLIND = "sepformer:sepformer_3mix"
_RECOVERED = "sepformer:voiceprint_recovery"


def _anonymous(c: _SpeechCandidate, x: np.ndarray) -> bool:
    return bool(
        c.speaker_id is None
        and not c.identity_ambiguous
        and c.display_name is None
        and bool(c.clips)
        and 0.0 < finite_real(c.confidence, "speech confidence") <= 1
        and valid_embedding(c.embedding)
        and isinstance(c.audio, np.ndarray)
        and not np.ma.isMaskedArray(c.audio)
        and c.audio.shape == x.shape
        and c.audio.dtype.kind == "f"
        and np.isfinite(c.audio).all()
        and np.any(c.audio)
    )


def propose_pair(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
    norm: float,
    ratio: float,
) -> list[_SpeechCandidate] | None:
    """原有恢复都没通过时，才为两条匿名盲分轨再取一组独立观测。"""
    cfg = engine.config
    if (
        engine.sample_rate != 16000
        or len(old) != 2
        or not 0.18 <= ratio < 0.30
        # 局部活动模型的 10 秒上下文还要留出第二次推理的 0.8 秒偏移。
        or not 2 * engine.sample_rate <= len(x) <= 9.2 * engine.sample_rate
        or cfg.num_speakers != -1
        or cfg.max_speakers < 3
        or cfg.speaker_count_mode != "adaptive"
        or cfg.identity_review != "auto"
        or cfg.single != "all"
        or cfg.gallery_guided
        or cfg.refine_crowded_speech
        or cfg.cinematic_vocals
        or cfg.recover_dialogue_gaps
        or cfg.legacy_raw_context
        or cfg.continuous_sepformer_stems
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_diarization
        or not cfg.enable_target_extraction
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_crosstalk_gating
        or engine._music_first_state is not None
        or engine._pending_speech_bus is not None
        or engine._gallery is not None
        or engine._gallery_warning
        or engine._blind_separator is None
        or engine._semantic is None
        or engine._diarizer is None
        or engine._pair_separator is None
        or engine._wideband is None
        or not engine._pair_separator.has_local_weights
        or not engine._wideband.has_local_weights
        or not all(
            _anonymous(c, x) and c.origins in ((_BLIND,), (_BLIND, _RECOVERED))
            for c in old
        )
    ):
        return None
    # 旧残差可能还扣掉了最终未入选的轨。不能拿这样的残差评判改善。
    actual = x - old[0].audio - old[1].audio
    if not np.linalg.norm(actual - residual) <= 1e-5 * norm:
        return None
    # 有一轨已经反复检测到两位说话人时，先前的三人检查优先。
    if contains_two_voices(engine, old) or not consistent_role(
        engine, x, "speech", strict=True
    ):
        return None
    fresh = independent_dialogue(engine, x, minimum=2)
    if (
        not fresh
        or len(fresh) != 2
        or not all(
            _anonymous(c, x) and (ORIGIN in c.origins or ACTIVITY_ORIGIN in c.origins)
            for c in fresh
        )
    ):
        return None
    return fresh


def _keeps_soft_words(
    before: np.ndarray,
    after: np.ndarray,
    other: np.ndarray,
    new_other: np.ndarray,
    rate: int,
) -> bool:
    """轻声被减弱时，只有新旧对轨都已含有更响的同相声音才能当作串音。"""
    # 强于本轨峰值功率约 −24 dB 的短音，不能以串音为由丢弃。
    if not preserves_speech(before, after, rate, relative_floor=0.004):
        return False
    # 80 ms 半窗步进，补齐结尾。较强的短促起音已由上方 10 ms 检查覆盖。
    width = round(0.08 * rate)
    last = len(before) - width
    starts = np.r_[np.arange(0, last, width // 2), last]
    original = before.astype(np.float64)
    power = np.cumsum(np.r_[0.0, original * original])
    margin = np.cumsum(np.r_[0.0, original * (after - 0.5 * original)])
    energy = power[starts + width] - power[starts]
    kept = margin[starts + width] - margin[starts]
    for start in starts[(energy > 1e-4 * energy.max()) & (kept < 0)]:
        region = slice(start, start + width)
        word = before[region]
        for peer in (other[region], new_other[region]):
            if (
                np.linalg.norm(peer) <= np.linalg.norm(word)
                or correlation(word, peer) < 0.5
            ):
                return False
    return True


def verified_pair(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    result: list[_SpeechCandidate],
) -> bool:
    """按最终槽位验证，包括复用的原始波形。不能靠挪走旧词解释残差。"""
    rate = engine.sample_rate
    sources = [c.audio for c in result]
    if len(result) != 2:
        return False
    zero = np.zeros_like(x)
    # 淡入淡出会移动几毫秒的边界，原来每句在新时间线仍应有完整的 ASR 选区。
    tolerance = min(0.010, engine.config.fade_ms / 1000)
    for i, (guide, current) in enumerate(zip(old, result, strict=True)):
        # 一个旧槽位只能交给对应的新槽位解释，波形和声纹都要能双向区分。
        if (
            correlation(guide.audio, current.audio) < 0.88
            or abs(correlation(guide.audio, result[1 - i].audio)) >= 0.13
            or not all(
                any(
                    a <= lo + tolerance and b >= hi - tolerance
                    for a, b, _ in current.clips
                )
                for lo, hi, _ in guide.clips
            )
            or not accounted_speech([guide], [current], zero, zero, rate)
            or not _keeps_soft_words(
                guide.audio, current.audio, old[1 - i].audio, result[1 - i].audio, rate
            )
            or not consistent_role(engine, current.audio, "speech", strict=True)
        ):
            return False
        for a, b in ((old, result), (result, old)):
            score, rival, margin = engine._target_match(
                a[i].embedding, b[i].embedding, [b[1 - i].embedding]
            )
            if (
                not all(
                    isinstance(z, (float, np.floating)) and np.isfinite(z)
                    for z in (score, rival, margin)
                )
                or score < engine._engine_config.match_threshold
                or not engine._match_passes_consistency(score, margin)
            ):
                return False
    return confirms_activity(engine, x, sources, result, strict=True)


def _anchored_spans(
    guide: _SpeechCandidate,
    peer: _SpeechCandidate,
    proposal: _SpeechCandidate,
) -> list[tuple[float, float]]:
    """补音须与原发言相接，两人共同空白的区间不能新增波形或字幕选区。"""
    prior = [(a, b) for a, b, _ in guide.clips]
    covered = merge_intervals([*prior, *((a, b) for a, b, _ in peer.clips)])
    joined = merge_intervals(
        [
            *prior,
            *(
                (max(lo, a), min(hi, b))
                for lo, hi in covered
                for a, b, _ in proposal.clips
                if a < hi and b > lo
            ),
        ]
    )
    if any(not any(a < hi and b > lo for a, b in prior) for lo, hi in joined):
        return []
    return joined


def refresh_pair(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    proposed: list[_SpeechCandidate],
    remaining: np.ndarray,
    ratio: float,
    norm: float,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """各自独立的声源与旧轨一致时，补音后用实际导出的样本重新验证。"""
    # 另一人的旧轨须已被独立观测确认保留。两边都想换时，
    # 双旧轨的共同静音处可能另有很轻的第三人，不能交给单个提案。
    changed = [i for i in range(2) if old[i].audio is not proposed[i].audio]
    if len(changed) != 1:
        return None
    target = changed[0]
    other = 1 - target
    if not explains_mixture(
        x, np.stack([c.audio for c in proposed]), engine.sample_rate
    ) or not verified_pair(engine, x, old, proposed):
        return None
    rate = engine.sample_rate
    regions = merge_intervals(
        unexplained_regions(x, x - old[0].audio - old[1].audio, rate)
    )
    if not regions:
        return None
    guide, candidate = old[target], proposed[target]
    spans = _anchored_spans(guide, old[other], candidate)
    if not spans:
        return None
    delta = additions(
        engine,
        x,
        np.stack([g.audio for g in old]),
        np.stack([c.audio for c in proposed]),
    )
    if delta is None or not np.isfinite(delta).all():
        return None
    # 超限窗口之外只补原本被裁掉的部分。
    prior_spans = [(a, b) for a, b, _ in guide.clips]
    ones = np.ones_like(x)
    fade = engine.config.fade_ms
    prior = _fade_regions(ones, rate, prior_spans, fade_ms=fade)
    missing = _fade_regions(ones, rate, regions, fade_ms=fade)
    change = delta[target] * np.maximum(1 - prior, missing)
    change = _fade_regions(change, rate, spans, fade_ms=fade)
    audio = guide.audio + change
    if (
        not np.any(change)
        or not preserves_speech(guide.audio, audio, rate)
        or not preserves_speech_bands(guide.audio, audio, rate)
    ):
        return None
    residual = remaining - (audio - guide.audio)
    if np.linalg.norm(residual) > 0.62 * ratio * norm:
        return None
    if not explains_mixture(x, np.stack((audio, old[other].audio)), rate):
        return None
    voice = engine._embed_track(audio, spans)
    score = finite_real(
        engine._speech_probability(normalize_level(audio)), "speech confidence"
    )
    if (
        not valid_embedding(voice)
        or voice.shape != guide.embedding.shape
        or not engine.config.semantic_speech_threshold <= score <= 1.0
    ):
        return None
    result = old.copy()
    result[target] = replace(
        candidate,
        audio=audio,
        embedding=voice,
        clips=tuple((a, b, score) for a, b in spans),
        confidence=score,
        origins=tuple(
            dict.fromkeys(
                (
                    *candidate.origins,
                    *(f"guide:{o}" for o in guide.origins),
                    PAIR_ORIGIN,
                )
            )
        ),
    )
    if not verified_pair(engine, x, old, result) or not confirms_extensions(
        engine._pair_separator, guide, result[target], rate=rate
    ):
        return None
    return result, residual
