"""在整段有配乐时拆开同一条轨里的两位主说话人，明确保留未解决重叠。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..audio import normalize_level, rms_dbfs
from ..errors import BvrError
from ..models.sync import wideband_checkpoint
from .activity_support import shared_activity
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .overlap_complement import _moving_copy
from .pair_identity import verified_owner
from .role_context import contextual_speech
from .shift_consensus import separation_views, stable_groups, tile_evidence
from .single_music_track import single_music_track
from .spoken_music import _scores
from .sung_evidence import correlation
from .types import _MusicFirstState, _SpeechCandidate

ORIGIN = "sepformer:partial_music_dialogue"


def _estimates(
    engine: _DecomposerContext, mix: np.ndarray, state: _MusicFirstState
) -> tuple[np.ndarray, np.ndarray] | None:
    """三个 SepFormer 偏移必须稳定，独立宽带模型需一一对应两位主讲与配乐。"""
    sep = engine._wideband
    if (
        sep is None
        or wideband_checkpoint(sep.root, download=False, asset=sep.asset) is None
    ):
        return None
    views = separation_views(engine, mix)
    if len(views) != 3:
        return None
    groups = stable_groups(views, mix, 3, engine.sample_rate)
    if len(groups) != 1:
        return None
    images = groups[0]
    bed = state.accompaniment_scaled
    scores = [correlation(x, bed) for x in images]
    music = int(np.argmax(scores))
    if scores[music] < 0.75 or sorted(scores)[1] > 0.4:
        return None
    parts = _scores(engine, images[music])
    if parts["music"] < 0.75 or parts["singing"] > 0.10:
        return None
    voices = np.delete(images, music, axis=0)
    if correlation(voices.sum(0), state.vocals_scaled) < 0.85:
        return None
    wide = sep.separate(mix)
    if (
        not isinstance(wide, np.ndarray)
        or wide.dtype.kind != "f"
        or wide.shape != images.shape
        or not np.isfinite(wide).all()
    ):
        return None
    sims = np.array(
        [[correlation(x, y) for y in wide] for x in (*voices, images[music])]
    )
    order = np.argmax(sims, axis=1)
    if len(set(order)) < 3 or np.min(sims.max(1)) < 0.85:
        return None
    witness = wide[order[:2]]
    _, bad, power = tile_evidence(voices, witness, engine.sample_rate)
    if np.any((power * bad).sum(1) > 0.10 * power.sum(1)):
        return None
    if any(_moving_copy(x, y, engine.sample_rate) for x, y in (voices, voices[::-1])):
        return None
    for x in (*voices, *witness):
        s = _scores(engine, x)
        if (
            s["speech"] < max(0.8, engine.config.semantic_speech_threshold)
            or s["music"] > 0.35
            or s["singing"] > 0.1
            or not contextual_speech(engine, x, score=_scores)
        ):
            return None
    return voices, witness


def _vad(engine: _DecomposerContext, y: np.ndarray) -> np.ndarray | None:
    mask = np.zeros(len(y), dtype=bool)
    last = 0
    for seg in engine._segmenter.segments(normalize_level(y), engine.sample_rate):
        if not last <= seg.start_sample < seg.end_sample <= len(y):
            return None
        mask[seg.start_sample : seg.end_sample] = True
        last = seg.end_sample
    return mask


def _bounds(
    engine: _DecomposerContext,
    core: tuple[int, int],
    x: np.ndarray,
    z: np.ndarray,
    owner: Callable[[np.ndarray], int | None],
    index: int,
) -> tuple[int, int] | None:
    """允许补回与旧对白相邻的漏词。独立两套估计须在相同位置有语音，且各自声纹吻合。"""
    rate = engine.sample_rate
    a, b = core
    first, second = _vad(engine, x), _vad(engine, z)
    if first is None or second is None:
        return None
    both = first & second
    if both[a:b].mean() < 0.50:
        return None
    spans = _frame_activity_intervals(
        x,
        rate,
        frame_ms=40,
        hop_ms=20,
        relative_floor_db=40,
        absolute_floor_dbfs=-60,
        min_duration_seconds=0.06,
    )
    for s, e in spans:
        left, right = round(s * rate), round(e * rate)
        if right <= a or left >= b:
            continue
        for lo, hi in ((left, a), (b, right)):
            if lo >= hi or both[lo:hi].sum() < 0.35 * rate:
                continue
            # 无法确认的首尾仍保留在原背景，不能借核心重叠的证据延伸。
            if hi - lo > 2 * rate or correlation(x[lo:hi], z[lo:hi]) < 0.85:
                continue
            for y in (x[lo:hi], z[lo:hi]):
                scores = _scores(engine, y)
                if (
                    scores["speech"] < 0.85
                    or max(scores["singing"], scores["music"]) > 0.1
                    or owner(y) != index
                ):
                    break
            else:
                a, b = min(a, lo), max(b, hi)
    return a, b


def _explains_old(
    old: np.ndarray, estimates: np.ndarray, rate: int, threshold: float
) -> bool:
    """先核对未经校正的估计，不能把后面强制保留的旧轨总和当作新证据。"""
    for seconds in (0.08, 0.50):
        width, step = round(seconds * rate), round(0.02 * rate)
        last = len(old) - width
        for start in (*range(0, last, step), last):
            sl = slice(start, start + width)
            y, z = old[sl], estimates[:, sl]
            level = rms_dbfs(y)
            if level is None or level < threshold:
                continue
            if np.sum(z * z) < (y @ y) / 8:
                return False
            if seconds == 0.50 and (
                correlation(z.sum(0), y) < 0.6
                or max(correlation(x, y) for x in z) < 0.5
            ):
                return False
    return True


def _local_support(
    old: np.ndarray, parts: np.ndarray, rate: int, threshold: float
) -> bool:
    """不能靠相反相位的两条大信号抵消来满足重建，也不能让原来可听的词失去对应。"""
    width, step = round(0.08 * rate), round(0.02 * rate)
    last = len(old) - width
    for start in (*range(0, last, step), last):
        sl = slice(start, start + width)
        y, z = old[sl], parts[:, sl]
        level = rms_dbfs(y)
        if level is None or level < threshold:
            if any((v := rms_dbfs(x)) is not None and v >= threshold for x in z):
                return False
        elif np.sum(z * z) > 4 * (y @ y) or max(correlation(x, y) for x in z) < 0.5:
            return False
    return True


def _split(
    engine: _DecomposerContext,
    mix: np.ndarray,
    state: _MusicFirstState,
    old: np.ndarray,
    span: tuple[float, float],
    voices: np.ndarray,
    witness: np.ndarray,
) -> list[_SpeechCandidate] | None:
    rate, cfg = engine.sample_rate, engine.config
    a, b = round(span[0] * rate), round(span[1] * rate)
    threshold = min(cfg.min_track_rms_dbfs, -40.0)
    if not all(
        _explains_old(old[a:b], xs[:, a:b], rate, threshold) for xs in (voices, witness)
    ):
        return None
    owner = verified_owner(engine, voices)
    if owner is None:
        return None
    limits = []
    for i, (x, z) in enumerate(zip(voices, witness, strict=True)):
        if owner(z) != i or correlation(x[a:b], old[a:b]) < 0.40:
            return None
        bounds = _bounds(engine, (a, b), x, z, owner, i)
        if bounds is None:
            return None
        limits.append(bounds)

    # 核心区间逐采样保留旧轨总和，用局部功率分摊估计和原轨之间的误差。
    # 淡入淡出只作用于估计，旧轨不做第二次淡入淡出。
    out = np.stack(
        [_fade_regions(x, rate, [span], fade_ms=cfg.fade_ms) for x in voices]
    )
    power = uniform_filter1d(voices**2, round(0.16 * rate), axis=1).clip(min=0)
    weights = (power + 1.0e-12) / (power.sum(0) + 2.0e-12)
    out += weights * (old - out.sum(0))
    if not np.allclose(old, out.sum(0), rtol=0, atol=1e-6) or not _local_support(
        old[a:b], out[:, a:b], rate, threshold
    ):
        return None
    candidates = []
    vad = np.ones(len(mix), dtype=bool)
    for i, (lo, hi) in enumerate(limits):
        extra = [(u / rate, v / rate) for u, v in ((lo, a), (b, hi)) if v > u]
        if extra:
            out[i] += _fade_regions(voices[i], rate, extra, fade_ms=cfg.fade_ms)
        y = out[i]
        c = engine._analyze_candidate(y, ORIGIN)
        level = rms_dbfs(y[lo:hi])
        if (
            c is None
            or not 0.8 <= c.confidence <= 1.0
            or level is None
            or level < cfg.min_track_rms_dbfs
            or owner(y[lo:hi]) != i
            or any(owner(part) != i for part in np.array_split(y[a:b], 2))
            or not contextual_speech(engine, y[lo:hi], score=_scores)
        ):
            return None
        activity = np.zeros_like(vad)
        for start, end, _ in c.clips:
            activity[round(start * rate) : round(end * rate)] = True
        vad &= activity
        candidates.append(
            replace(
                c, audio=y, clips=((lo / rate, hi / rate, c.confidence),), cluster_id=i
            )
        )
    common = shared_activity(
        engine,
        [normalize_level(y) for y in (mix, state.vocals_scaled, old, *voices, *out)],
        (2, 2, 2, 1, 1, 1, 1),
        fixed_slots=(0, 1, 2, 5, 6),
    )
    if common is None:
        return None
    joint = (common & vad)[a:b]
    if joint.mean() < 0.40 or any(
        part.mean() < 0.25 for part in np.array_split(joint, 2)
    ):
        return None
    return sorted(candidates, key=lambda c: c.start)


def partial_music_dialogue(
    engine: _DecomposerContext, mix: np.ndarray, tracks: list[_SpeechCandidate]
) -> list[_SpeechCandidate] | None:
    """只复核原来一条连续对白里有至少两人在说话的短配乐场景。"""
    source = single_music_track(engine, mix, tracks)
    if source is None:
        return None
    state, span = source
    old, rate = tracks[0].audio, engine.sample_rate
    a, b = round(span[0] * rate), round(span[1] * rate)
    if (
        not 0 <= a < b <= len(mix)
        or b - a < 2 * rate
        or np.any(old[:a])
        or np.any(old[b:])
        or any(
            dict(f.scores)["music"] < 0.40 or dict(f.scores)["singing"] > 0.10
            for f in state.mixture_frames
        )
    ):
        return None
    try:
        raw, bed = _scores(engine, mix), _scores(engine, state.accompaniment_scaled)
        if (
            min(raw["speech"], raw["music"], bed["music"]) < 0.65
            or max(raw["singing"], bed["singing"]) > 0.10
        ):
            return None
        common = shared_activity(
            engine,
            [normalize_level(y) for y in (mix, state.vocals_scaled, old)],
            (2, 2, 2),
            fixed_slots=(0, 1, 2),
        )
        if common is None or common[a:b].mean() < 0.50:
            return None
        pair = _estimates(engine, mix, state)
        if pair is None:
            return None
        return _split(engine, mix, state, old, span, *pair)
    except (BvrError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError):
        return None
