"""Recover a program position when one source has genuine solo passages."""

from __future__ import annotations

import numpy as np

from .program_positions import consistent_positions


def solo_positions(
    mid: np.ndarray, side: np.ndarray, rate: int
) -> tuple[float, float] | None:
    size = max(1, round(0.2 * rate))
    stop = len(mid) // size * size
    if stop < 10 * size or len(mid) != len(side):
        return None
    a, b = (z[:stop].reshape(-1, size).astype(float) for z in (mid, side))
    energy = np.einsum("ij,ij->i", a, a)
    live = energy > max(1e-12, 0.018 * float(energy.max()))
    ratio = (a * b).sum(axis=1) / np.maximum(energy, 1e-12)
    error = b - ratio[:, None] * a
    pure = live & ((error * error).sum(axis=1) < 0.0001 * energy)
    if np.count_nonzero(pure) < 3:
        return None
    p = float(np.median(ratio[pure]))
    if np.max(abs(ratio[pure] - p)) > 0.025 or abs(p) > 1.01:
        return None
    # Null the observed solo position. Scale the remaining image by requiring
    # its local cross-covariance with the accompaniment to be small. Check
    # independently on two disjoint sections with substantial foreground.
    diff = b - p * a
    ex = (diff * diff).sum(axis=1)
    cross = (diff * a).sum(axis=1)
    active = live & (ex > max(1e-10, 0.035 * float(ex.max())))
    if active.sum() < 5:
        return None
    ids = np.flatnonzero(active)
    data = []
    for subset in (ids, *np.array_split(ids, 2)):
        den = float(cross[subset].sum())
        total = float(ex[subset].sum())
        if abs(den) < 0.4 * total:
            return None
        data.append(p + total / den)
    other = data[0]
    if (
        max(abs(q - other) for q in data[1:]) > 0.09
        or abs(other - p) < 0.40
        or abs(other) > 1.01
    ):
        return None
    # A local camera cut can leave long solo evidence but move the foreground.
    # Veto strong sections whose inferred second direction disagrees.
    for chunk in np.array_split(ids, max(1, len(ids) // 3)):
        den = cross[chunk].sum()
        if abs(den) < 1e-10 or abs(p + ex[chunk].sum() / den - other) > 0.18:
            return None
    pair = min(p, other), max(p, other)
    spans = np.array_split(
        np.stack((mid, side)), max(2, int(np.ceil(len(mid) / (3.0 * rate)))), axis=1
    )
    return pair if consistent_positions(spans, pair, rate) else None
