"""Test a missing syllable and its putative owner in both retrieval directions."""

from itertools import pairwise

import numpy as np

from .soundtrack_word_identity import _reference
from .sung_evidence import correlation


def _preference(engine, prompt, mixture, a, b):
    r = engine.sample_rate
    core = slice(r // 3, -r // 3)
    y = engine._extractor.extract(mixture, reference=prompt)[core]
    return correlation(y, a[core]) - correlation(y, b[core])


def _retrieves(engine, unknown, reference, rival, gain):
    mixture = reference + rival * gain

    def test(z):
        return _preference(engine, z, mixture, reference, rival)

    yes, no = test(reference), test(rival)
    if yes < 0.22 or no > -0.22:
        return False
    measured = test(unknown)
    return measured > 0.22 and measured - no >= 0.78 * (yes - no)


def reciprocal_owner(engine, candidate, anchors, rivals):
    """Only the isolated references appear in the test mixes; none enter the exported audio."""
    rate = engine.sample_rate
    ref = lambda z: _reference(z, rate)
    owner, query = ref(np.concatenate(anchors)), ref(candidate)
    # A separator that favors whichever voice is louder will also pass its own
    # prompt. Require opposite, calibrated answers and swap the unknown/enrolled roles.
    for i, other in enumerate(rivals):
        foil = np.roll(ref(other), round((0.20 + 0.17 * i) * rate))
        if not (
            _retrieves(engine, query, owner, foil, 0.85)
            and _retrieves(engine, owner, query, foil, 1.15)
        ):
            return False
    # If prompts for the candidate and a known anchor distinguish their own
    # streams in a direct competition, they cannot confirm common ownership.
    anchor = ref(anchors[0])
    holdout = ref(anchors[-1])
    mix = anchor + query
    p = _preference(engine, query, mix, query, anchor)
    others = [_preference(engine, z, mix, query, anchor) for z in (anchor, holdout)]
    return p - min(others) < 0.38


def owned_fragments(engine, wave, anchors, rivals):
    """A later interruption must not inherit the identity of the start of a word."""
    # The full candidate has already passed. Verify what will actually be
    # exported a fraction of a syllable at a time, including the final tail.
    edges = np.linspace(
        0,
        len(wave),
        max(2, int(np.ceil(len(wave) / (0.18 * engine.sample_rate)))) + 1,
        dtype=int,
    )
    pieces = []
    for lo, hi in pairwise(edges):
        part = wave[lo:hi]
        if np.linalg.norm(part) > 0.05 * np.linalg.norm(wave) and reciprocal_owner(
            engine, part, anchors, rivals
        ):
            pieces.append((int(lo), int(hi)))
    return pieces
