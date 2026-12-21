"""Disambiguate neighbouring references using known two-voice remixes from this input."""

import numpy as np

from ..audio import normalize_level
from .sung_evidence import correlation


def confirms_neighbor(engine, target, leader, rival):
    r = engine.sample_rate
    if engine._extractor is None:
        return False
    width = min(len(leader), len(rival), round(1.6 * r))
    if width < 0.65 * r:
        return False

    def excerpt(z):
        hop = 80
        power = np.convolve(z[::hop] ** 2, np.ones(max(1, width // hop)), mode="valid")
        i = min(int(np.argmax(power)) * hop, len(z) - width)
        return normalize_level(z[i : i + width])

    a, b = map(excerpt, (leader, rival))

    def prompt(z):
        part = np.pad(z, (0, round(0.08 * r)))
        return normalize_level(np.tile(part, int(np.ceil(3.2 * r / len(part)))))

    if abs(correlation(a, b)) > 0.20:
        return False
    opposite = False
    for shift, gain in [(0, 1.0), (round(0.22 * r), 1.22)]:
        other = np.roll(b, shift) * gain
        tiled = np.tile(a + other, max(5, int(np.ceil(4 * r / width))))

        def margin(ref, tiled, other):
            result = engine._extractor.extract(tiled, reference=prompt(ref))[
                width : 4 * width
            ]
            return correlation(result, np.tile(a, 3)) - correlation(
                result, np.tile(other, 3)
            )

        target_score = margin(target, tiled, other)
        rival_score = margin(b, tiled, other)
        if target_score < 0.06 or target_score - rival_score < 0.20:
            return False
        opposite |= rival_score < -0.15
    return opposite
