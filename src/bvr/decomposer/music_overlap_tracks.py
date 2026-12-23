"""Assign verified local speech images without changing other speakers or turns."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .context import _DecomposerContext
from .types import _SpeechCandidate


def assign_pair(
    engine: _DecomposerContext,
    tracks: list[_SpeechCandidate],
    pair: list[_SpeechCandidate],
    anchors: dict[int, np.ndarray],
    lo: int,
    hi: int,
    offset: int,
) -> tuple[int, int] | None:
    rate = engine.sample_rate
    duration = hi - lo
    active = [
        i
        for i, t in enumerate(tracks)
        if any(round(e * rate) > lo and round(s * rate) < hi for s, e, _ in t.clips)
    ]
    if not 1 <= len(active) <= 2:
        return None
    signals = np.column_stack(
        [c.audio[offset : offset + duration] for c in pair]
    ).astype(np.float64)
    old = sum((tracks[i].audio[lo:hi] for i in active), start=np.zeros(duration))
    # Old turn slices may each contain both voices, so validate the old total
    # before using either of its provisional speaker labels for assignment.
    coeff, _, rank, _ = np.linalg.lstsq(signals, old, rcond=None)
    err = old - signals @ coeff
    energy = old @ old
    # A quiet word can disappear while the global fit still looks good. Reject
    # proposals with no significant support for material already in the guides.
    missing = old[np.max(np.abs(signals), axis=1) < 0.05 * np.abs(old)]
    if (
        energy <= 1e-12
        or rank < 2
        or np.any(coeff < 0)
        or err @ err > 0.27 * energy
        or missing @ missing > 0.02 * energy
    ):
        return None
    limit = min(
        engine.config.max_speakers,
        engine.config.num_speakers
        if engine.config.num_speakers > 0
        else engine.config.max_speakers,
    )
    ids = list(range(min(len(tracks) + 1, limit)))
    scores = np.full((2, len(ids)), -np.inf)
    embeddings = np.stack([c.embedding for c in pair])
    match = engine._engine_config.match_threshold
    registered = {t.speaker_id: i for i, t in enumerate(tracks) if t.speaker_id}
    for i in ids:
        if i >= len(tracks):
            for j, c in enumerate(pair):
                if c.speaker_id not in registered:
                    scores[j, i] = 0.0
            continue
        t = tracks[i]
        retained = any(
            round(s * rate) < lo or round(e * rate) > hi for s, e, _ in t.clips
        )
        if retained or i in anchors:
            anchor = anchors.get(i, t.embedding)
            if anchor.size != embeddings.shape[1]:
                continue
            sim = embeddings @ anchor
            for j in range(2):
                if (
                    sim[j] >= match
                    and sim[j] - sim[1 - j]
                    >= engine.config.extraction_consistency_margin
                ):
                    scores[j, i] = 2 + sim[j]
        else:
            waveform = t.audio[lo:hi]
            denom = np.linalg.norm(waveform) * np.linalg.norm(signals, axis=0)
            scores[:, i] = 1 + np.clip(
                waveform @ signals / np.maximum(denom, 1e-12), 0.0, 1.0
            )
        for j, c in enumerate(pair):
            if t.speaker_id and t.speaker_id != c.speaker_id:
                scores[j, i] = -np.inf
            if c.speaker_id and registered.get(c.speaker_id, i) != i:
                scores[j, i] = -np.inf
    options = [
        (scores[0, i] + scores[1, j], i, j)
        for i, j in permutations(ids, 2)
        if all(k in (i, j) for k in active)
    ]
    if not options:
        return None
    score, i, j = max(options, key=lambda item: item[0])
    return (i, j) if np.isfinite(score) else None


def spliced_clips(
    old: tuple[tuple[float, float, float], ...],
    new: tuple[tuple[float, float, float], ...],
    lo: float,
    hi: float,
    begin: float,
    left_fade: float,
    right_fade: float,
) -> tuple[tuple[float, float, float], ...]:
    spans = []
    for s, e, p in old:
        if s < lo + left_fade:
            spans.append((s, min(e, lo + left_fade), p))
        if e > hi - right_fade:
            spans.append((max(s, hi - right_fade), e, p))
    spans.extend((max(lo, begin + s), min(hi, begin + e), p) for s, e, p in new)
    result: list[tuple[float, float, float]] = []
    for s, e, p in sorted(spans):
        if e <= s:
            continue
        if result and s <= result[-1][1]:
            a, b, q = result[-1]
            result[-1] = (a, max(b, e), max(q, p))
        else:
            result.append((s, e, p))
    return tuple(result)
