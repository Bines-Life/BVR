"""Check a short utterance by using it to retrieve its putative speaker from another mix."""

import numpy as np

from ..audio import normalize_level
from .sung_evidence import correlation


def _reference(z, rate):
    unit = np.pad(normalize_level(z), (0, round(0.064 * rate)))
    return np.resize(unit, 3 * rate)


def returns_to_speaker(engine, token, reader, singer):
    """Known reader and singer prompts calibrate each test; the disputed word never enters the test mixture."""
    rate = engine.sample_rate
    if min(len(reader), len(singer)) < 0.72 * rate:
        return False
    q, a, b = [_reference(z, rate) for z in (token, reader, singer)]
    mid = slice(rate // 3, 3 * rate - rate // 3)
    affinity = []

    def preference(prompt, test, rival):
        out = engine._extractor.extract(test, reference=prompt)[mid]
        return correlation(out, a[mid]) - correlation(out, rival[mid])

    for offset, gain in [(0, 0.93), (round(0.37 * rate), 1.13)]:
        rival = np.roll(b, offset) * gain
        test = a + rival

        pos, neg = preference(a, test, rival), preference(b, test, rival)
        if pos < 0.22 or neg > -0.22:
            return False
        affinity.append((preference(q, test, rival) - neg) / (pos - neg))
    # The word must favor the reader overall and stay distinguishable from the
    # singer even in the arrangement that favors the competing voice.
    return min(affinity) > 0.20 and np.mean(affinity) > 0.55
