"""复核整段同时说话却被切成首尾相接话轮的短配乐录音。"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np

from ..audio import normalize_level, rms_dbfs
from ..errors import BvrError
from ..models.sync import wideband_checkpoint
from ..timeline import merge_intervals
from .activity_support import shared_activity
from .constants import _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
from .context import _DecomposerContext
from .identity_review import model_vectors
from .music_first_turns import _signal_residual_ratio
from .music_overlap_evidence import MusicPair, verified_music_pair
from .shift_consensus import disputed_tiles, separation_views, stable_groups
from .solo_turns import can_group_turns
from .spoken_music import _scores
from .sung_evidence import correlation
from .types import _MusicFirstState, _SpeechCandidate

ORIGIN = "sepformer:continuous_music_overlap"


def _corroborated(images: np.ndarray, estimate: np.ndarray, rate: int) -> bool:
    """另一组独立估计必须解释两条对白和伴奏，不能以同一通道重复作证。"""
    if (
        not isinstance(estimate, np.ndarray)
        or estimate.dtype.kind not in "if"
        or estimate.shape != images.shape
        or not np.isfinite(estimate).all()
    ):
        return False
    scores = np.array([[correlation(a, b) for b in estimate] for a in images])
    order = np.argmax(scores, axis=1)
    if len(set(order)) != 3 or not np.all(scores.max(axis=1) >= 0.90):
        return False
    return not np.any(disputed_tiles(images, estimate[order], rate))


def _role_evidence(engine: _DecomposerContext, images: np.ndarray) -> bool:
    """逐窗排除歌唱、音乐误当对白及对白在伴奏中残留。"""
    for index, x in enumerate(images):
        for part in (x, *np.array_split(x, 3)):
            s = _scores(engine, part)
            if s["singing"] >= 0.10:
                return False
            if index == 2:
                if s["music"] < 0.70 or s["speech"] >= 0.30:
                    return False
            elif (
                s["speech"] < max(0.80, engine.config.semantic_speech_threshold)
                or s["music"] >= 0.4
            ):
                return False
    return True


def _local_support(
    old: np.ndarray, images: np.ndarray, rate: int, min_dbfs: float
) -> bool:
    """旧片段整体拟合良好仍可能漏掉一个词。重叠短窗逐一复核，包含末窗。"""
    width, hop = round(0.080 * rate), round(0.020 * rate)
    last = len(old) - width
    for start in (*range(0, last, hop), last):
        part = slice(start, start + width)
        signal = old[part]
        level = rms_dbfs(signal)
        if level is None or level < min_dbfs:
            continue
        basis = images[:, part].T
        energy = float(signal @ signal)
        # 伴奏能解释局部串音，但不能为两路对白同时近乎静音提供依据。
        if np.sum(basis[:, :2] ** 2) < energy / 64:
            return False
        gains = np.linalg.lstsq(basis, signal, rcond=None)[0]
        residual = signal - basis @ np.clip(gains, 0.0, 1.5)
        if not residual @ residual <= 0.5 * energy:
            # 旧片段刚过门槛时，拟合余量可能已低于可成轨电平。
            missing = rms_dbfs(residual)
            if missing is None or not missing < min_dbfs:
                return False
    return True


def _preserved(
    engine: _DecomposerContext,
    images: np.ndarray,
    tracks: list[_SpeechCandidate],
) -> bool:
    """两路声纹应全程稳定。每一条旧发言都必须保留对应的声音和身份。"""
    models, _ = engine._identity_models()
    if models is None or len(models) != 2:
        return False
    nets = [m.embed for m in models]
    rate = engine.sample_rate

    def vectors(x: np.ndarray) -> np.ndarray:
        v = model_vectors(nets, normalize_level(x), rate)
        if not np.isfinite(v).all() or np.min(np.linalg.norm(v, axis=1)) < 1e-5:
            raise ValueError("声纹无效")
        return v

    voices = images[:2]
    centers = [vectors(x) for x in voices]
    if not all(
        correlation(a, b) < ceiling
        for a, b, ceiling in zip(*centers, (0.50, 0.40), strict=True)
    ):
        return False
    margin = max(0.1, engine.config.extraction_consistency_margin)
    threshold = max(0.35, engine.config.extraction_consistency_threshold)

    def owner(x: np.ndarray) -> int | None:
        query = vectors(x)
        scores = np.array(
            [
                [correlation(a, b) for a, b in zip(query, center, strict=True)]
                for center in centers
            ]
        )
        i = int(np.argmax(scores[:, 0]))
        if np.all(scores[i] >= (max(threshold, 0.50), threshold)) and np.all(
            scores[i] - scores[1 - i] >= margin
        ):
            return i
        return None

    for i, x in enumerate(voices):
        if any(owner(part) != i for part in np.array_split(x, 2)):
            return False
    found = set()
    for track in tracks:
        for start, end, _ in track.clips:
            region = slice(round(start * rate), round(end * rate))
            old = track.audio[region]
            if not _local_support(
                old, images[:, region], rate, engine.config.min_track_rms_dbfs
            ):
                return False
            design = voices[:, region].T
            weights, _, rank, _ = np.linalg.lstsq(design, old, rcond=None)
            if (
                rank != 2
                or not np.all(weights >= 0)
                or np.linalg.norm(old - design @ weights) > 0.40 * np.linalg.norm(old)
            ):
                return False
            identity = owner(old)
            if identity is None:
                return False
            found.add(identity)
    return len(found) == 2


def continuous_pair(
    engine: _DecomposerContext,
    state: _MusicFirstState,
    mix: np.ndarray,
    tracks: list[_SpeechCandidate],
) -> MusicPair | None:
    """局部替换未成功时复核短单声道录音。所有旧片段都通过才整体替换。"""
    rate, cfg = engine.sample_rate, engine.config
    duration = len(mix) / rate
    wide = getattr(engine, "_wideband", None)
    if (
        wide is None
        or state.route != "turn_grouping"
        or not 3 <= duration <= 8
        or not 1 <= len(tracks) <= 3
        or state.vocal_music_intervals
        or state.unclassified_intervals
        or state.conservative_embedding_fallbacks
        or state.unresolved_overlap
        or cfg.single != "all"
        or cfg.cinematic_vocals
        or cfg.gallery_guided
        or not cfg.enable_music_separation
        or not cfg.enable_blind_speaker_separation
        or cfg.max_speakers < 2
        or not can_group_turns(engine)
        or not engine._has_identity_models()
        or any(t.speaker_id or t.identity_ambiguous or not t.clips for t in tracks)
    ):
        return None
    turns = sorted((s, e) for t in tracks for s, e, _ in t.clips)
    # 只处理一段连续的、互不重叠的旧话轮，不动前后独白和真正分开的对白。
    if (
        not 2 <= len(turns) <= 6
        or turns[0][0] > 1
        or turns[-1][1] < duration - 1
        or any(not (0 <= s < e <= duration and e - s >= 0.6) for s, e in turns)
        or merge_intervals(turns) != merge_intervals(state.speech_intervals)
        or any(abs(b - c) > 1 / rate for (_, b), (c, _) in pairwise(turns))
    ):
        return None
    last = 0
    for frame in state.mixture_frames:
        if (
            not 0 <= frame.start < frame.end <= duration
            or round(frame.start * rate) != last
            or not 0 <= dict(frame.scores).get("singing", 1) < 0.15
        ):
            return None
        last = round(frame.end * rate)
    if last != len(mix):
        return None
    try:
        bed = _scores(engine, state.accompaniment_scaled)
        if bed["music"] < 0.70 or bed["speech"] >= 0.50 or bed["singing"] >= 0.10:
            return None
        if wideband_checkpoint(wide.root, download=False, asset=wide.asset) is None:
            return None
        pair = verified_music_pair(
            engine, mix, None, state.vocals_scaled, state.accompaniment_scaled
        )
        if pair is None or len(pair.speakers) != 2:
            return None
        images = np.stack([*(t.audio for t in pair.speakers), pair.accompaniment])
        if (
            images.shape != (3, len(mix))
            or not np.isfinite(images).all()
            or _signal_residual_ratio(mix, images.sum(axis=0)) > 0.10
            or _signal_residual_ratio(state.vocals_scaled, images[0] + images[1])
            > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
        ):
            return None
        common = shared_activity(
            engine,
            [normalize_level(x) for x in (mix, state.vocals_scaled, *images[:2])],
            (2, 2, 1, 1),
            # 原混音及独立人声只能检出两个人。已分离轨的静音可能导致
            # 同一个人换槽，按单帧人数和两种声纹模型复核这些轨。
            fixed_slots=(0, 1),
        )
        if common is None:
            return None
        covered = np.zeros(len(mix), dtype=bool)
        for t in pair.speakers:
            active = np.zeros(len(mix), dtype=bool)
            for s, e, _ in t.clips:
                if not 0 <= s < e <= duration:
                    return None
                active[round(s * rate) : round(e * rate)] = True
            level = rms_dbfs(t.audio[active])
            if level is None or not level >= cfg.min_track_rms_dbfs:
                return None
            common &= active
            covered |= active
        if any(not covered[round(s * rate) : round(e * rate)].all() for s, e in turns):
            return None
        if common.mean() < 0.40 or any(
            x.mean() < 0.25 for x in np.array_split(common, 2)
        ):
            return None
        if not _role_evidence(engine, images):
            return None
        views = separation_views(engine, mix)
        if len(views) != 3:
            return None
        stable = stable_groups(views, mix, 3, rate)
        if not stable or not _corroborated(images, stable[0], rate):
            return None
        witness = wide.separate(mix)
        if witness is None or not _corroborated(images, witness, rate):
            return None
        if not _preserved(engine, images, tracks):
            return None
    except (BvrError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError):
        return None
    speakers = [
        replace(t, origins=(*t.origins, ORIGIN), cluster_id=i)
        for i, t in enumerate(pair.speakers)
    ]
    return MusicPair(speakers, pair.accompaniment, False)
