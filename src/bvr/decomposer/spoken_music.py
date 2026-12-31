"""在有配乐的对白中确认被误划为歌声的独立发言。"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, isfinite

import numpy as np

from .._soundscape_taxonomy import family_scores
from ..audio import normalize_level, rms_dbfs
from ..errors import BvrError
from ..soundscape import SoundscapeFrame
from .constants import _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
from .context import _DecomposerContext
from .identity_review import model_vectors
from .solo_turns import can_group_turns
from .sung_evidence import correlation
from .types import _ClassifiedVocalRegion, _SpeechCandidate

ORIGIN = "soundtrack:verified_spoken_turn"


def _scores(engine: _DecomposerContext, x: np.ndarray) -> dict[str, float]:
    """未返回的歌声和音乐分数不能当作零。"""
    assert engine._semantic is not None
    if not np.isfinite(x).all() or np.linalg.norm(x) < 1e-5:
        raise ValueError("无可复核的人声或伴奏")
    raw = engine._semantic.probabilities(normalize_level(x), engine.sample_rate)
    if not {"Speech", "Music", "Singing"} <= raw.keys() or not all(
        0 <= score <= 1 for score in raw.values()
    ):
        raise ValueError("音频标签证据不完整")
    return family_scores(raw)


def _speech_score(
    engine: _DecomposerContext, voice: np.ndarray, bed: np.ndarray
) -> float:
    """伴奏须解释音乐，且整段和各个独立小窗都应只含对白。"""
    music = _scores(engine, bed)
    if not (
        music["music"] >= 0.5 and music["singing"] <= 0.10 and music["speech"] < 0.5
    ):
        return 0.0
    confidence = 1.0
    parts = np.array_split(voice, max(2, ceil(len(voice) / (2 * engine.sample_rate))))
    for part in (voice, *parts):
        s = _scores(engine, part)
        if not (
            s["speech"] >= max(0.85, engine.config.semantic_speech_threshold)
            and s["singing"] <= 0.08
            and s["music"] < 0.50
        ):
            return 0.0
        confidence = min(confidence, s["speech"])
    return float(confidence)


def _confirmed_activity(engine: _DecomposerContext, y: np.ndarray) -> bool:
    """两个不同位置的单人帧和 VAD 要在同一批采样上覆盖发言主体。"""
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    rate = engine.sample_rate
    common = np.zeros(len(y), dtype=bool)
    last = 0
    for segment in engine._segmenter.segments(normalize_level(y), rate):
        if not last <= segment.start_sample < segment.end_sample <= len(y):
            return False
        common[segment.start_sample : segment.end_sample] = True
        last = segment.end_sample
    for offset in (0, rate):
        reading = diarizer.local_activity([y], offset)
        if reading is None:
            return False
        labels, centers, hop = reading
        if (
            centers.ndim != 1
            or not centers.size
            or centers.dtype.kind not in "iu"
            or labels.ndim != 3
            or labels.shape[:2] != (1, len(centers))
            or not np.all((labels == 0) | (labels == 1))
            or np.count_nonzero(labels[0].any(axis=0)) != 1
            or not 0 < hop <= 0.04
        ):
            return False
        step = round(hop * rate)
        if (
            step < 1
            or np.any(centers < 0)
            or np.any(centers >= len(y))
            or not np.all(np.diff(centers) == step)
        ):
            return False
        mask = np.zeros(len(y), dtype=bool)
        for center in centers[labels[0].any(axis=1)]:
            start = int(center) - step // 2
            mask[max(0, start) : min(len(y), start + step)] = True
        common &= mask
    return bool(
        common.mean() >= 0.70
        and all(part.mean() >= 0.50 for part in np.array_split(common, 2))
    )


def _distinct_voice(
    engine: _DecomposerContext, y: np.ndarray, existing: list[_SpeechCandidate]
) -> np.ndarray | None:
    """两半须为同一人。逐段与已有对白比较，避免把回来的说话人再分一轨。"""
    rate = engine.sample_rate
    embedding = engine._embed_track(y, [(0.0, len(y) / rate)])
    if any(
        not np.isfinite(v).all() or np.linalg.norm(v) < 1e-5
        for v in (embedding, *(t.embedding for t in existing))
    ) or any(
        not correlation(embedding, t.embedding)
        < engine.config.music_first_speaker_similarity
        for t in existing
    ):
        return None
    models, _ = engine._identity_models()
    if models is None or len(models) != 2:
        return None
    nets = [m.embed for m in models]

    def vectors(audio: np.ndarray) -> np.ndarray:
        if not np.isfinite(audio).all() or np.linalg.norm(audio) < 1e-5:
            raise ValueError("无可复核的发言")
        v = model_vectors(nets, normalize_level(audio), rate)
        if not np.isfinite(v).all() or np.min(np.linalg.norm(v, axis=1)) < 1e-5:
            raise ValueError("声纹无效")
        return v

    left, right = (vectors(part) for part in np.array_split(y, 2))
    if not all(
        correlation(a, b) >= floor
        for a, b, floor in zip(left, right, (0.5, 0.4), strict=True)
    ):
        return None
    whole = vectors(y)
    for track in existing:
        for start, end, _ in track.clips:
            prior = vectors(track.audio[round(start * rate) : round(end * rate)])
            if not all(
                correlation(a, b) < limit
                for a, b, limit in zip(whole, prior, (0.40, 0.32), strict=True)
            ):
                return None
    return embedding


def spoken_turn(
    engine: _DecomposerContext,
    region: _ClassifiedVocalRegion,
    interval: tuple[float, float],
    vocal: np.ndarray,
    accompaniment: np.ndarray,
    frames: Sequence[SoundscapeFrame],
    existing: list[_SpeechCandidate],
) -> _SpeechCandidate | None:
    """已分组的说话人保持不变。只有完整、独立的新发言才可转移原歌声轨。"""
    cfg = engine.config
    rate = engine.sample_rate
    start, end = interval
    if (
        cfg.single != "all"
        or cfg.cinematic_vocals
        or cfg.gallery_guided
        or not cfg.enable_music_separation
        or not 0 < len(existing) < cfg.max_speakers
        or sum(len(t.clips) for t in existing) > 12
        or not 0 <= start <= region.start < region.end <= end <= len(vocal) / rate
        or vocal.shape != accompaniment.shape
        or region.kind != "vocal_music"
        or not max(2.0, cfg.min_speaker_track_seconds, cfg.min_solo_evidence_seconds)
        <= region.duration
        <= 8.0
        or not 0.20 <= region.speech_probability < 0.50
        or not 0 <= region.singing_probability < 0.10
        or not 0.50 <= region.music_probability <= 1
        or not can_group_turns(engine)
        or not engine._has_identity_models()
        or engine._semantic is None
        or engine._diarizer is None
    ):
        return None
    margin = _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
    for t in existing:
        if (
            t.speaker_id
            or t.identity_ambiguous
            or not t.clips
            or any(
                not 0.5 <= b - a <= 8 or (a < end + margin and b > start - margin)
                for a, b, _ in t.clips
            )
        ):
            return None
    # 逐帧检查原声，不能用整段均值掩盖中间的一小段唱词。
    covered = region.start
    for frame in frames:
        if not (
            isfinite(frame.start) and isfinite(frame.end) and frame.start < frame.end
        ):
            return None
        if frame.end <= start - margin or frame.start >= end + margin:
            continue
        if (
            not 0 <= dict(frame.scores).get("singing", 1.0) < 0.15
            or frame.start > covered
        ):
            return None
        covered = max(covered, frame.end)
    if covered < region.end:
        return None
    lo, hi = round(region.start * rate), round(region.end * rate)
    y = vocal[lo:hi]
    # 在原分析尺度检查响度。扩边不能夹带另一段演唱。
    padded = vocal[round(start * rate) : round(end * rate)]
    if not np.isfinite(padded).all():
        return None
    level = rms_dbfs(y)
    if (
        level is None
        or not level >= cfg.min_track_rms_dbfs
        or np.linalg.norm(padded) > 1.01 * np.linalg.norm(y)
    ):
        return None
    try:
        confidence = _speech_score(engine, y, accompaniment[lo:hi])
        if not confidence or not _confirmed_activity(engine, y):
            return None
        embedding = _distinct_voice(engine, y, existing)
        if embedding is None:
            return None
    except (BvrError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return None
    return _SpeechCandidate(
        audio=vocal,
        clips=((start, end, confidence),),
        embedding=embedding,
        confidence=confidence,
        origins=("spleeter:music_first_vocals", ORIGIN),
        cluster_id=max((t.cluster_id or 0) for t in existing) + 1,
    )
