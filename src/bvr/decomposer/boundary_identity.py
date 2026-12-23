"""Test ownership of a short waveform between two known competing voices."""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .sung_evidence import correlation


def _flanks(source, width, middle, offset):
    length = 2 * width + middle
    pos = round(offset * len(source)) % len(source)
    result = np.resize(normalize_level(source), pos + length)[pos:]
    result[width : width + middle] = 0
    fade = max(1, round(0.016 * width))
    result[width - fade : width] *= np.linspace(1, 0, fade)
    result[-width : -width + fade] *= np.linspace(0, 1, fade)
    return result


def _vote(model, source, refs, width, target):
    outputs = model.separate(source)
    if outputs is None:
        return None
    # Track BOTH labels on BOTH flanks; channel order is local to each run.
    ranks = np.array(
        [
            [
                [correlation(z[k], q[k]) for q in refs]
                for k in (slice(0, width), slice(-width, None))
            ]
            for z in outputs
        ]
    )
    ids = ranks.mean(axis=1).argmax(axis=0)
    if ids[0] == ids[1] or any(
        ranks[i, :, k].min() < 0.54
        or (ranks[i, :, k] - ranks[i, :, 1 - k]).min() < 0.15
        for k, i in enumerate(ids)
    ):
        return None
    power = max(1.0e-10, float(target @ target))
    return [float(outputs[i][width:-width] @ target) / power for i in ids]


def matches_boundary(engine, query, owner, rival):
    """Both separators must track both flanks without mixing either cue into the query."""
    rate = engine.sample_rate
    if (
        engine._pair_separator is None
        or engine._wideband is None
        or min(len(owner), len(rival)) < 0.75 * rate
        or not 0.12 * rate <= len(query) <= 0.85 * rate
        or np.linalg.norm(query) < 1.0e-6
    ):
        return False
    width = round(0.78 * rate)
    third = []
    for i in range(2):
        a = _flanks(owner, width, len(query), 0.17 + 0.23 * i)
        b = _flanks(rival, width, len(query), 0.48 + 0.23 * i) * (
            0.85 if i == 0 else 1.21
        )
        target = normalize_level(query) * (0.90 if i == 0 else 1.05)
        signal = a + b
        signal[width:-width] = target
        vote = _vote(engine._pair_separator, signal, (a, b), width, target)
        if vote is None or vote[0] < 0.80 or vote[1] > 0.20:
            return False
        # Leave a third output free for an unfamiliar voice in the center.
        vote = _vote(engine._wideband, signal, (a, b), width, target)
        if vote is None or vote[1] > 0.20 or vote[0] < 0.30:
            return False
        third.append(vote[0])
    return max(third) >= 0.75
