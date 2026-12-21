"""Use consistently identified phrases separated by a measured pause as track pieces."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .types import _SpeechCandidate


def phrase_blocks(x: np.ndarray, rate: int) -> list[tuple[int, int]]:
    # Keep the lead-in silence with the following phrase. Never cut a voiced
    # word merely to fit a model window. Find a path of 2–8 second excerpts;
    # a short breath inside a sentence need not become a cut.
    w = max(1, round(0.01 * rate))
    energy = (np.pad(x, (0, -len(x) % w)).reshape(-1, w) ** 2).mean(1)
    quiet = energy < 0.0005 * energy.max()
    edges = np.diff(np.r_[False, quiet, False].astype(int))
    gaps = [
        int(a) * w
        for a, b in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        if (b - a) * w >= 0.24 * rate and a
    ]
    points = [0, *gaps, len(x)]
    parents = {0: (0, -1)}
    for i, hi in enumerate(points[1:], 1):
        for j in range(i - 1, -1, -1):
            length = hi - points[j]
            if length > 8 * rate:
                break
            if (
                length >= 2 * rate
                and j in parents
                and (i not in parents or parents[j][0] + 1 < parents[i][0])
            ):
                parents[i] = (parents[j][0] + 1, j)
    end = len(points) - 1
    if end not in parents or parents[end][0] < 2:
        return []
    cuts = [len(x)]
    while end:
        end = parents[end][1]
        cuts.append(int(points[end]))
    return list(pairwise(reversed(cuts)))


def phrase_order(engine, group, reference):
    # Do not force an unmatched fourth voice into the nearest of three slots.
    indices = []
    for i, c in enumerate(group):
        scores = [float(c.embedding @ ref.embedding) for ref in reference]
        k = int(np.argmax(scores))
        ref = reference[k]
        if (
            c.speaker_id != ref.speaker_id
            or c.identity_ambiguous
            or ref.identity_ambiguous
            or k in indices
        ):
            return None
        for a, b, rivals in (
            (c, ref, [t for j, t in enumerate(reference) if j != k]),
            (ref, c, [t for j, t in enumerate(group) if j != i]),
        ):
            score, _, margin = engine._target_match(
                a.embedding, b.embedding, [v.embedding for v in rivals]
            )
            if (
                score < engine._engine_config.match_threshold
                or not engine._match_passes_consistency(score, margin)
            ):
                return None
        indices.append(k)
    return indices


def join_phrases(engine, x, blocks, groups, origin, reference=None):
    if reference is None:
        reference = next((g for g in groups if len(g) == 3), None)
    if reference is None:
        return None
    rate = engine.sample_rate
    signals = [np.zeros_like(x) for _ in reference]
    clips = [[] for _ in reference]
    origins = [[] for _ in reference]
    confidence = [1.0] * len(reference)
    for (lo, hi), group in zip(blocks, groups, strict=True):
        order = phrase_order(engine, group, reference)
        if order is None:
            return None
        for k, c in zip(order, group, strict=True):
            signals[k][lo:hi] = c.audio
            clips[k].extend((lo / rate + a, lo / rate + b, p) for a, b, p in c.clips)
            origins[k].extend(c.origins)
            confidence[k] = min(confidence[k], c.confidence)
    result = [
        _SpeechCandidate(
            z,
            tuple(times),
            engine._embed_track(z, [(a, b) for a, b, _ in times]),
            p,
            tuple(dict.fromkeys([*used, origin])),
        )
        for z, times, p, used in zip(signals, clips, confidence, origins, strict=True)
    ]
    engine._assign_known_identities(result)
    if any(
        c.speaker_id != ref.speaker_id or c.identity_ambiguous
        for c, ref in zip(result, reference, strict=True)
    ):
        return None
    return result
