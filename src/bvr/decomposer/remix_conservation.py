"""Check the existing speech and identify any pre-existing residual beside a retained guide."""

from __future__ import annotations

import numpy as np

from .fragment_evidence import complementary
from .residual_witness import explains_mixture


def _frames(x, width):
    return np.pad(x, (0, -len(x) % width)).reshape(-1, width)


def retains_fragments(pieces, rendered, rate):
    original = np.sum(pieces, axis=0)
    if not complementary(pieces, original, rate):
        return False
    change = rendered - original
    width = round(0.32 * rate)
    for offset in (0, width // 2):
        delta = _frames(change[offset:], width)
        for piece in pieces:
            chunks = _frames(piece[offset:], width)
            power = (chunks**2).sum(axis=1)
            active = power > max(1e-10, 0.02 * power.max())
            # Don't remove an old word hidden in a short fragment. Allow at
            # most 1 dB reduction of its coherent amplitude on any active tile.
            if np.any(
                (delta * chunks).sum(axis=1)[active]
                < (10 ** (-1 / 20) - 1) * power[active]
            ):
                return False
    return True


def anchored_fit(mix, old, new, narrow, wide, retained, rate):
    if explains_mixture(mix, new, rate):
        return True
    if not retained:
        return False
    width = round(0.32 * rate)
    rem = _frames(mix - new.sum(axis=0), width)
    previous = _frames(mix - old.sum(axis=0), width)
    power = (_frames(mix, width) ** 2).sum(axis=1)
    error, before = (rem**2).sum(axis=1), (previous**2).sum(axis=1)
    if error.sum() > min(0.04 * power.sum(), before.sum()):
        return False
    bad = error > 0.09 * np.maximum(power, 0.01 * power.max())
    if np.any(error[bad] > before[bad]):
        return False
    # A preserved singleton can already be missing a syllable. Two other
    # measurements of those unchanged voices must independently explain the
    # signed residual at precisely those instants. Never waive a new hole.
    for source in (narrow, wide):
        diagnostic = new.copy()
        diagnostic[retained] = source[retained]
        if not explains_mixture(mix, diagnostic, rate):
            return False
        delta = _frames((source[retained] - new[retained]).sum(axis=0), width)
        if np.any(((rem[bad] - delta[bad]) ** 2).sum(axis=1) > 0.09 * error[bad]):
            return False
    return True
