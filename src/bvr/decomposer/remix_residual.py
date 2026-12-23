"""Restore a fragment group's missing speech only where two models hear it in the residual."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .audio_ops import _fade_regions
from .band_ownership import _smooth, _spec, _wave


def _align(groups, estimates):
    # Use the same correspondence for the entire recording; never let a
    # local permutation hide a swap between speakers at a phrase boundary.
    order = min(
        permutations(range(len(estimates)), len(groups)),
        key=lambda o: np.linalg.norm(groups - estimates[list(o)]),
    )
    return estimates[list(order)]


def supported_residual(mix, groups, narrow, wide, spans, rate, fade_ms):
    rem = _spec(mix - groups.sum(axis=0))
    power = np.maximum(1e-14, _smooth(np.abs(rem) ** 2))

    def support(measured):
        missing = _spec(_align(groups, measured) - groups)
        return np.clip(_smooth(np.real(missing * np.conj(rem))) / power, 0, 1)

    a, b = support(narrow), support(wide)
    result = groups.copy()
    for i, clips in enumerate(spans):
        if not clips:  # An intact existing speaker is never modified.
            continue
        rivals = np.delete(np.maximum(a, b), i, axis=0).max(axis=0)
        fraction = np.maximum(0, np.minimum(a[i], b[i]) - rivals)
        result[i] += _fade_regions(
            _wave(rem * fraction, len(mix)), rate, clips, fade_ms=fade_ms
        )
    return result


def agreed_corrections(mix, groups, narrow, wide, spans, rate, fade_ms):
    """Only correct a fragment sum where both independent changes agree in phase."""
    narrow, wide = _align(groups, narrow), _align(groups, wide)
    result = groups.copy()
    for i, clips in enumerate(spans):
        if not clips:
            continue
        n, w = _spec(narrow[i] - groups[i]), _spec(wide[i] - groups[i])
        power = np.maximum(1e-14, 0.5 * _smooth(np.abs(n) ** 2 + np.abs(w) ** 2))
        support = np.clip(_smooth(np.real(n * np.conj(w))) / power, 0, 1)
        delta = _wave(support * (n + w) * 0.5, len(mix))
        result[i] += _fade_regions(delta, rate, clips, fade_ms=fade_ms)
    return result, narrow, wide
