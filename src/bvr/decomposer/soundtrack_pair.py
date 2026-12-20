"""Resolve the two voices in a co-located vocal bus using independent waveform estimates."""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from .soundtrack_cues import Cue
from .sung_evidence import correlation, scores


def _same_turn(engine, full, c, d):
    a, b = sorted((c, d), key=lambda z: z.lo)
    r = engine.sample_rate
    if engine._diarizer is None or abs(a.hi - b.lo) > r * 0.15 or b.hi - a.lo > r * 8:
        return False
    clipped = full[a.lo : b.hi]
    diar = engine._diarizer.process(normalize_level(clipped), r)
    segs = diar.raw_segments or diar.segments
    labels = {s.speaker for s in segs}
    if len(labels) != 1:
        return False
    if a.vector @ b.vector < engine.config.music_first_speaker_similarity:
        return False
    return all(
        sum(
            max(0, min(s.end, (z.hi - a.lo) / r) - max(s.start, (z.lo - a.lo) / r))
            for s in segs
        )
        > min(0.32, 0.55 * (z.hi - z.lo) / r)
        for z in (a, b)
    )


def separate_roles(
    engine,
    full,
    v,
    cues: list[Cue],
    lo: int,
    hi: int,
    active: list[int],
    song_refs,
    tracks,
    proposals=None,
):
    rate = engine.sample_rate
    x = full[lo:hi]
    cues = [
        c
        for c in cues
        if (c.hi <= lo or c.lo >= hi) and (not active or c.owner in active)
    ]
    if (
        not cues
        or engine._pair_separator is None
        or engine._wideband is None
        or engine._extractor is None
        or len(v) < rate * 1.35
    ):
        return None
    pair = engine._pair_separator.separate(v)
    if proposals is not None:
        proposals["pair"] = pair
    if pair is None or len(pair) != 2:
        return None
    energy = np.linalg.norm(pair, axis=1)
    if energy.min() < 0.16 * np.linalg.norm(v) or abs(correlation(*pair)) > 0.40:
        return None
    alt = engine._wideband.separate(v)
    if proposals is not None:
        proposals["alternate"] = alt
    if alt is None:
        return None
    agreement = np.array([[correlation(lane, q) for q in alt] for lane in pair])
    witnesses = np.argmax(agreement, axis=1)
    if (
        witnesses[0] == witnesses[1]
        or min(agreement[i, k] for i, k in enumerate(witnesses)) < 0.68
    ):
        return None
    vectors = [engine._embedder.embed(normalize_level(z), rate) for z in pair]
    opts = []
    for j in range(2):
        k = 1 - j
        for cue in cues:
            score = float(vectors[j] @ cue.vector)
            margin = score - float(vectors[k] @ cue.vector)
            if score >= 0.23 and margin > 0.12:
                opts.append((margin, score, j, cue))
    if not opts:
        return None
    opts.sort(reverse=True, key=lambda item: item[:2])
    diff, _, j, cue = opts[0]
    k = 1 - j
    for z in opts[1:]:
        if diff - z[0] >= engine.config.extraction_consistency_margin:
            break
        if z[2] != j:
            return None
        if z[3].owner != cue.owner:
            if not _same_turn(engine, full, cue, z[3]):
                return None
            cue = max((cue, z[3]), key=lambda c: c.hi - c.lo)

    def extract(src):
        return engine._extractor.extract(
            np.pad(src, (0, max(0, 4 * rate - len(src)))), reference=cue.prompt
        )[: len(src)]

    if scores(engine, pair[j])["speech"] < 0.70:
        return None
    # Independent evidence that the other lane is sung is essential before
    # taking anything OUT of an already active dialogue track.
    tagged = scores(engine, pair[k])
    sung = tagged["singing"] > max(0.18, tagged["speech"] + 0.06) or any(
        (a >= hi or b <= lo)
        and (
            (
                other @ vectors[k] > 0.45
                and other @ vectors[k] - other @ vectors[j] > 0.18
            )
            or (
                confidence > 0.35
                and other @ vectors[k] > 0.30
                and other @ (vectors[k] - vectors[j]) > 0.08
            )
        )
        for a, b, other, confidence in song_refs
    )
    # Two different exported tracks and two independent blind models can
    # corroborate a singer even when the target extractor follows the louder voice.
    old_pair = (
        len(active) == 2
        and sung
        and correlation(tracks[cue.owner].audio[lo:hi], pair[j]) > 0.80
        and any(
            i != cue.owner and correlation(tracks[i].audio[lo:hi], pair[k]) > 0.75
            for i in active
        )
    )
    if not old_pair:
        for src in (x, v):
            resp = extract(src)
            a = correlation(resp, pair[j])
            b = correlation(resp, pair[k])
            if a < 0.48 or a - b < 0.12:
                return None
    return cue.owner, pair[j], pair[k], bool(sung)


def competing_song(guide, voice, singer):
    def spec(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    v = abs(spec(voice)) ** 2
    s = abs(spec(singer)) ** 2
    kept = spec(guide) * s / (v + s + 1e-12)
    return istft(kept, nperseg=512, noverlap=384)[1][: len(guide)].astype("float32")
