"""短对白中，复核孤立歌声标签引起的错误伴奏分配。"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np

from ..audio import normalize_level, rms_dbfs
from ..errors import BvrError
from ..models.sync import wideband_checkpoint
from ..timeline import merge_intervals
from .activity_support import shared_activity
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .echo_filter import estimate_echo
from .overlap_complement import _moving_copy
from .pair_identity import verified_owner
from .role_context import contextual_speech
from .shift_consensus import separation_views, stable_groups, tile_evidence
from .solo_turns import can_group_turns
from .spoken_music import _scores
from .sung_evidence import correlation
from .types import _MusicFirstState, _SpeechCandidate

ORIGIN = "sepformer:reflected_dialogue"


def _isolated_label(state: _MusicFirstState, n: int, rate: int) -> bool:
    """原混音各帧都缺少音乐证据，仅一帧歌声过线，且该帧语音分更高。"""
    count = last = 0
    for frame in state.mixture_frames:
        scores = dict(frame.scores)
        singing = scores.get("singing", 1)
        if (
            not isfinite(frame.start)
            or not isfinite(frame.end)
            or not 0 <= frame.speech_probability <= 1
            or len(scores) != len(frame.scores)
            or round(frame.start * rate) != last
            or not last < round(frame.end * rate) <= n
            or not 0 <= scores.get("music", 1) < 0.25
            or not 0 <= singing <= 1
        ):
            return False
        if singing >= 0.5:
            if not singing < frame.speech_probability <= 1:
                return False
            count += 1
        last = round(frame.end * rate)
    return last == n and count == 1 and len(state.mixture_frames) >= 3


def _spoken_bed(engine: _DecomposerContext, mix: np.ndarray, bed: np.ndarray) -> bool:
    """原混音只有强语音，伴奏估计也偏向说话，至少半段明确支持对白。"""
    raw, back = _scores(engine, mix), _scores(engine, bed)
    if (
        raw["speech"] < 0.85
        or max(raw["music"], raw["singing"]) > 0.10
        or back["speech"] < 0.50
        or back["speech"] <= back["music"]
        or back["singing"] > 0.10
    ):
        return False
    halves = [_scores(engine, x) for x in np.array_split(bed, 2)]
    return all(s["singing"] <= 0.10 for s in halves) and any(
        s["speech"] >= max(0.65, 2 * s["music"]) for s in halves
    )


def _estimates(
    engine: _DecomposerContext, mix: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """拟合两路宽带估计。三种时间偏移的另一分离器还应给出唯一相符的分组。"""
    sep = engine._pair_separator
    if (
        sep is None
        or wideband_checkpoint(sep.root, download=False, asset=sep.asset) is None
    ):
        return None
    y = sep.separate(mix)
    if (
        not isinstance(y, np.ndarray)
        or y.shape != (2, len(mix))
        or y.dtype.kind != "f"
        or not np.isfinite(y).all()
    ):
        return None
    gains, _, rank, _ = np.linalg.lstsq(y.T.astype(float), mix, rcond=None)
    if rank != 2 or not np.all(gains > 0):
        return None
    pair = (gains[:, None] * y).astype(np.float32)
    if not np.isfinite(pair).all() or min(
        np.linalg.norm(pair, axis=1)
    ) < 0.25 * np.linalg.norm(mix):
        return None
    views = separation_views(engine, mix)
    if len(views) != 3:
        return None

    def agrees(a: np.ndarray, b: np.ndarray) -> bool:
        return all(correlation(x, z) >= 0.90 for x, z in zip(a, b, strict=True))

    # 同一人的细碎流有时可归入不同声道。所有稳定分组须唯一配对，
    # 并与跨偏移最稳定的一组逐人相符，不能挑有利的一次作证。
    witness = None
    for group in stable_groups(views, mix, 2, engine.sample_rate):
        aligned = [order for order in (group, group[::-1]) if agrees(pair, order)]
        if len(aligned) != 1:
            return None
        if witness is None:
            witness = aligned[0]
        elif not agrees(witness, aligned[0]):
            return None
    return (pair, witness) if witness is not None else None


def _checked_speech(
    engine: _DecomposerContext,
    mix: np.ndarray,
    pair: np.ndarray,
    witness: np.ndarray,
    vad: list[tuple[float, float]],
) -> bool:
    """至少两种估计同时测得同一路反射。去回声仅用于复核，交付保留房间声。"""
    rate = engine.sample_rate
    dry = []
    dry_witness = []
    reflected = False
    for x, z in zip(pair, witness, strict=True):
        path, other = estimate_echo(x, rate), estimate_echo(z, rate)
        if path is not None:
            if other is None or not any(
                a == b and u * v > 0 for a, u in path.taps for b, v in other.taps
            ):
                return False
            reflected = True
            x = path.invert(x)
            z = other.invert(z)
        elif other is not None:
            return False
        dry.append(x)
        dry_witness.append(z)
    if not reflected or any(_moving_copy(x, y, rate) for x, y in (dry, dry[::-1])):
        return False
    for x in dry:
        s = _scores(engine, x)
        if (
            s["speech"] < max(0.85, engine.config.semantic_speech_threshold)
            or max(s["music"], s["singing"]) > 0.10
            or not contextual_speech(engine, x, score=_scores)
        ):
            return False
    # 插话可能只在其中一种估计中可见。两种分离器去反射后都应为单人，
    # 且重叠必须出现在相同的采样点。全段各轨均不能发生说话人切换。
    common = shared_activity(
        engine,
        [normalize_level(x) for x in (mix, *dry, *dry_witness)],
        (2, 1, 1, 1, 1),
        fixed_slots=(0, 1, 2, 3, 4),
    )
    if common is None:
        return False
    # 与两条最终波形各自实际通过 VAD 的时间取交集，不能用能量外扩来补足。
    for start, end in vad:
        common[: round(start * rate)] = False
        common[round(end * rate) :] = False
    if common.mean() < 0.35 or min(x.mean() for x in np.array_split(common, 2)) < 0.20:
        return False
    # 分离器只允许在重叠对白以外的极低能量区有分歧。
    _, bad, power = tile_evidence(pair, witness, rate)
    if np.any((bad * power).sum(1) > 0.01 * power.sum(1)):
        return False
    width = round(0.32 * rate)
    return all(
        not common[i * width : (i + 1) * width].any()
        for i in np.flatnonzero(bad.any(0))
    )


def _render(
    engine: _DecomposerContext, x: np.ndarray, index: int
) -> tuple[_SpeechCandidate, tuple[float, float]] | None:
    """只接纳一段连续语音，用紧邻 VAD 的可闻首尾保住轻声。"""
    rate = engine.sample_rate
    c = engine._analyze_candidate(x, ORIGIN)
    spans = _frame_activity_intervals(
        x,
        rate,
        frame_ms=40,
        hop_ms=20,
        relative_floor_db=40,
        absolute_floor_dbfs=-60,
        min_duration_seconds=0.06,
    )
    if c is None or len(c.clips) != 1 or len(spans) != 1:
        return None
    s, e = spans[0]
    lo, hi, _ = c.clips[0]
    if (
        not s <= lo < hi <= e
        or hi - lo < 0.60 * (e - s)
        or not engine.config.semantic_speech_threshold <= c.confidence <= 1
    ):
        return None
    audio = _fade_regions(x, rate, spans, fade_ms=engine.config.fade_ms)
    level = rms_dbfs(audio[round(s * rate) : round(e * rate)])
    if level is None or not level >= engine.config.min_track_rms_dbfs:
        return None
    return replace(c, audio=audio, clips=((s, e, c.confidence),), cluster_id=index), (
        lo,
        hi,
    )


def _retained(
    engine: _DecomposerContext,
    old: np.ndarray,
    tracks: list[_SpeechCandidate],
    residual: np.ndarray,
) -> bool:
    """背景只剩微弱误差。逐窗核对残差和旧语音的能量，以免整段平均掩盖丢词。"""
    if not np.isfinite(residual).all():
        return False
    level = rms_dbfs(residual)
    if level is not None and level >= -55:
        return False
    threshold = min(-40.0, engine.config.min_track_rms_dbfs)
    width, step = round(0.08 * engine.sample_rate), round(0.02 * engine.sample_rate)
    last = len(old) - width
    for start in (*range(0, last, step), last):
        part = slice(start, start + width)
        missing = rms_dbfs(residual[part])
        if missing is not None and missing >= threshold:
            return False
        prior = rms_dbfs(old[part])
        if prior is not None and prior >= threshold:
            power = sum(np.sum(t.audio[part] ** 2) for t in tracks)
            if power < np.sum(old[part] ** 2) / 16:
                return False
    return True


def reflected_dialogue(
    engine: _DecomposerContext, mix: np.ndarray, tracks: list[_SpeechCandidate]
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """仅复核单轨人声被孤立歌声标签误分的情形，证据不足保留原有全部轨道。"""

    state = engine._music_first_state
    cfg, rate = engine.config, engine.sample_rate
    if (
        state is None
        or state.route != "turn_grouping"
        or len(tracks) != 1
        or cfg.single != "all"
        or cfg.cinematic_vocals
        or cfg.gallery_guided
        or not cfg.enable_music_separation
        or not cfg.enable_blind_speaker_separation
        or cfg.max_speakers < 2
        or not 3 * rate <= len(mix) <= 8 * rate
        or not state.music_intervals
        or state.vocal_music_intervals
        or state.singing_rendered is not None
        or state.transferred_singing_intervals
        or state.verified_overlap_intervals
        or state.spatial_overlap_intervals
        or state.accompaniment_reference_residual is not None
        or any(v for k, v in vars(state).items() if k.startswith("soundtrack_"))
        or state.unclassified_intervals
        or state.unresolved_overlap
        or state.conservative_embedding_fallbacks
        or tracks[0].identity_ambiguous
        or tracks[0].speaker_id
        or not _isolated_label(state, len(mix), rate)
        or engine._blind_separator is None
        or engine._semantic is None
        or not can_group_turns(engine)
        or not engine._has_identity_models()
    ):
        return None
    spans = merge_intervals((s, e) for s, e, _ in tracks[0].clips)
    if len(spans) != 1 or spans != merge_intervals(state.speech_intervals):
        return None
    old, bed = tracks[0].audio, state.accompaniment_scaled
    if old.shape != mix.shape or bed.shape != mix.shape or not np.isfinite(old).all():
        return None
    try:
        if not _spoken_bed(engine, mix, bed):
            return None
        result = _estimates(engine, mix)
        if result is None:
            return None
        pair, witness = result
        # 旧人声和被划入伴奏的另一人必须分别对应两个不同的输出。
        i = int(np.argmax([correlation(x, old) for x in pair]))
        if correlation(pair[i], old) < 0.65 or correlation(pair[1 - i], bed) < 0.65:
            return None
        for start, end, _ in tracks[0].clips:
            if not 0 <= start < end <= len(mix) / rate or end - start < 0.60:
                return None
            at = slice(round(start * rate), round(end * rate))
            if (
                correlation(old[at], pair[i, at]) < 0.50
                or correlation(bed[at], pair[1 - i, at]) < 0.50
            ):
                return None
        owner = verified_owner(engine, pair)
        if (
            owner is None
            or owner(old) != i
            or any(owner(x) != j for j, x in enumerate(witness))
        ):
            return None
        # 最小化离两组独立估计的平方距离，同时保持宽带估计的人声总和。
        # 将每路的修正量减去两路平均值，不能把带限估计缺失的高频丢进背景。
        shift = witness - pair
        rendered = pair + 0.5 * (shift - shift.mean(axis=0))
        tracks_out: list[_SpeechCandidate] = []
        vad = []
        for j in (i, 1 - i):
            item = _render(engine, rendered[j], len(tracks_out))
            if item is None:
                return None
            track, interval = item
            if owner(track.audio) != j:
                return None
            tracks_out.append(track)
            vad.append(interval)
        if not _checked_speech(engine, mix, pair, witness, vad):
            return None
        covered = merge_intervals((s, e) for t in tracks_out for s, e, _ in t.clips)
        if (
            len(covered) != 1
            or covered[0][0] > spans[0][0]
            or covered[0][1] < spans[0][1]
        ):
            return None
        residual = mix - tracks_out[0].audio - tracks_out[1].audio
        if _retained(engine, old, tracks_out, residual):
            return tracks_out, residual
        return None
    except (BvrError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError):
        return None
