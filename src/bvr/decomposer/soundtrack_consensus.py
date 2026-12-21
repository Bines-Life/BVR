"""Recover words inside a sung passage when independent separators agree on both roles."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..audio import normalize_level
from .soundtrack_pair import _same_turn
from .sung_evidence import correlation, scores


def _windows(size, rate, duration=1.6):
    width = min(size, round(duration * rate))
    step = width // 2
    return [
        slice(i, i + width)
        for i in sorted({*range(0, size - width + 1, step), size - width})
    ]


def _support(y, alt, other, mixture, rate):
    """Keep the target only where the full-band and independent estimates agree."""
    hop = round(0.04 * rate)
    frames = (len(y) + hop - 1) // hop
    padded = lambda s: np.pad(s, (0, frames * hop - len(s))).reshape(frames, hop)
    a, b, c, v = map(padded, (y, alt, other, mixture))
    norm = lambda q: np.linalg.norm(q, axis=1)
    cross = lambda q: np.sum(a * q, axis=1) / np.maximum(1e-9, norm(a) * norm(q))
    accepted = (cross(b) > 0.62) & (cross(c) > 0.57) & (norm(a) > 0.18 * norm(v))
    if accepted.sum() * hop < 0.16 * rate:
        return np.zeros_like(y)
    mask = maximum_filter1d(accepted.astype(float), 3, mode="constant")
    return (
        y * np.interp(np.arange(len(y)), (np.arange(frames) + 0.5) * hop, mask)
    ).astype("float32")


def consensus_turn(engine, full, voice, lo, hi, cues, *, known_song, proposals=None):
    r = engine.sample_rate
    eligible = [c for c in cues if c.hi <= lo or c.lo >= hi]
    if (
        not eligible
        or len(voice) < 1.6 * r
        or any(
            z is None
            for z in (engine._pair_separator, engine._wideband, engine._blind_separator)
        )
    ):
        return None
    proposals = proposals or {}
    pair = (
        proposals["pair"]
        if "pair" in proposals
        else engine._pair_separator.separate(voice)
    )
    if (
        pair is None
        or len(pair) != 2
        or min(np.linalg.norm(z) for z in pair) < 0.15 * np.linalg.norm(voice)
        or abs(correlation(*pair)) > 0.40
    ):
        return None
    alt = (
        proposals["alternate"]
        if "alternate" in proposals
        else engine._wideband.separate(voice)
    )
    if alt is None:
        return None
    corr = np.array([[correlation(z, y) for y in alt] for z in pair])
    best = corr.argmax(axis=1)
    if best[0] == best[1] or min(corr[j, k] for j, k in enumerate(best)) < 0.68:
        return None
    blind = engine._blind_separator.separate(voice)
    opts = []
    emb = lambda z: engine._embedder.embed(normalize_level(z), r)
    for j in range(2):
        z, singer = pair[j], pair[1 - j]
        if scores(engine, z)["speech"] < 0.85:
            continue
        peer = max(blind, key=lambda b: correlation(z, b))
        if (
            correlation(z, peer) < 0.73
            or correlation(z, peer) - abs(correlation(singer, peer)) < 0.38
        ):
            continue
        y = _support(z, alt[best[j]], peer, voice, r)
        if np.linalg.norm(y) < 0.60 * np.linalg.norm(z):
            continue
        windows = _windows(len(y), r)
        tags = [
            scores(engine, singer[sl])
            for sl in windows
            if np.linalg.norm(singer[sl]) > 0.12 * np.linalg.norm(singer)
        ]
        # Classify the isolated partner: a voice-like mixture alone is not evidence of song.
        if not any(
            t["singing"] >= 0.18
            and (known_song or t["singing"] > max(0.38, t["speech"] + 0.12))
            for t in tags
        ):
            continue
        vv, vs = emb(y), emb(singer)
        local_views = {}
        for cue in eligible:
            own = float(vv @ cue.vector)
            margin = own - float(vs @ cue.vector)
            if own < 0.23 or margin < 0.04:
                continue
            witness = 0
            for sl in _windows(len(y), r, 2.6):
                if np.linalg.norm(y[sl]) < 0.35 * np.linalg.norm(
                    singer[sl]
                ) or np.linalg.norm(y[sl]) < 0.22 * np.linalg.norm(y):
                    continue
                # Check the voice in a fresh local split; either lane can switch order.
                if sl.start not in local_views:
                    local_views[sl.start] = engine._pair_separator.separate(voice[sl])
                local = local_views[sl.start]
                if local is None:
                    continue
                jj = int(np.argmax([correlation(z[sl], u) for u in local]))
                chosen = local[jj]
                rest = local[1 - jj]
                if (
                    correlation(chosen, z[sl]) < 0.78
                    or correlation(rest, singer[sl]) < 0.72
                ):
                    continue
                sub = emb(chosen)
                rival = emb(rest)
                value = float(sub @ cue.vector)
                if value >= 0.28 and value - float(rival @ cue.vector) > 0.12:
                    witness += 1
            if witness and (margin > 0.12 or witness >= 2):
                opts.append((own, j, cue, y, max(t["singing"] for t in tags)))
    if not opts:
        return None
    opts.sort(key=lambda opt: opt[0], reverse=True)
    val, j, cue, y, singing = opts[0]
    for score, k, c, _, _ in opts[1:]:
        if val - score > engine.config.extraction_consistency_margin:
            break
        if k != j or (cue.owner != c.owner and not _same_turn(engine, full, cue, c)):
            return None
        cue = max((cue, c), key=lambda c: c.hi - c.lo)
    # When taking singing OUT of existing dialogue, protect the entire speech
    # estimate, including uncertain frames. Only new dialogue needs the strict mask.
    return cue.owner, y if known_song else pair[j], pair[1 - j], singing
