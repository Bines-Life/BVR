"""Return an orphan clip to singing only when its waveform follows the singer."""

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .boundary_identity import matches_boundary
from .soundtrack_cues import spoken_cues
from .sung_evidence import correlation, scores


def _sung_tails(engine, state, tracks, song):
    r = engine.sample_rate
    if (
        len(tracks) < 2
        or state.route != "turn_grouping"
        or state.vocal_music_confidence < 0.7
    ):
        return {}
    result = {}
    cues = None
    for i, t in enumerate(tracks):
        if t.speaker_id or len(t.clips) != 1:
            continue
        a, b, _ = t.clips[0]
        sl = slice(round(a * r), round(b * r))
        part = t.audio[sl]
        if not 0.12 <= b - a <= 0.45 or np.linalg.norm(part) < 0.999 * np.linalg.norm(
            t.audio
        ):
            continue
        before = [
            (s, h)
            for s, h in state.vocal_music_intervals
            if h - s >= 2.5 and 0 <= a - h <= 0.35
        ]
        if not before or any(
            max(a, s) < min(b, h)
            for j, ot in enumerate(tracks)
            if j != i
            for s, h, _ in ot.clips
        ):
            continue
        if (
            correlation(part, state.vocals_scaled[sl]) < 0.78
            or scores(engine, part)["speech"] > 0.55
        ):
            continue
        if engine._segmenter.segments(normalize_level(np.pad(part, r // 3)), r):
            continue
        left, right = max(before, key=lambda sh: sh[1])
        start, stop = right - 1.70, right - 0.08
        if any(max(start, s) < min(stop, h) for ot in tracks for s, h, _ in ot.clips):
            continue
        ref = song[round(start * r) : round(stop * r)]
        if cues is None:
            cues = spoken_cues(engine, tracks)
        clean = [
            c
            for c in cues
            if c.owner != i
            and c.hi <= round(left * r)
            and tracks[c.owner].audio[c.lo : c.hi].size >= 0.80 * r
        ]
        if not clean or {q.owner for q in clean} != set(range(len(tracks))) - {i}:
            continue
        # The longest clean turn is the stable counterexample. Other established
        # speakers must not already have an embedding match for the orphan.
        c = max(clean, key=lambda c: c.hi - c.lo)
        v = engine._embedder.embed(normalize_level(part), r)
        if any(
            v @ q.vector >= engine.config.music_first_speaker_similarity for q in clean
        ):
            continue
        if matches_boundary(
            engine,
            part,
            ref,
            tracks[c.owner].audio[c.lo : min(c.hi, c.lo + 5 * r)],
        ):
            result[i] = (a, b)
    return result


def return_sung_tails(engine, state, tracks, song):
    """Move the actual exported tail, keeping all established dialogue tracks."""
    try:
        moves = _sung_tails(engine, state, tracks, song)
    except (BvrError, RuntimeError, ValueError, OSError):
        moves = {}
    if len(moves) == len(tracks):
        moves = {}
    r = engine.sample_rate
    for i, (a, b) in moves.items():
        sl = slice(round(a * r), round(b * r))
        song[sl] += tracks[i].audio[sl]
    return [i for i in range(len(tracks)) if i not in moves], list(moves.values())
