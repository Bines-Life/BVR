"""Corroborate a residual separation against the unmodified three-way mixture."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .shift_consensus import disputed_tiles
from .sung_evidence import correlation


def anchor_strength(anchor: np.ndarray, views: list[np.ndarray]) -> float:
    """A retained voice must have a unique, positive waveform match in every view."""
    score = 1.0
    for view in views:
        aff = [correlation(anchor, z) for z in view]
        k = int(np.argmax(aff))
        if (
            aff[k] < 0.90
            or max(abs(v) for i, v in enumerate(aff) if i != k) > 0.18
            or np.linalg.norm(anchor - view[k]) > 0.42 * np.linalg.norm(view[k])
        ):
            return 0.0
        score = min(score, aff[k])
    return score


def corroborated(
    x: np.ndarray, sources: np.ndarray, views: list[np.ndarray], rate: int
) -> bool:
    return aligned_observations(sources, views, rate) is not None and explains_mixture(
        x, sources, rate
    )


def aligned_observations(
    sources: np.ndarray, views: list[np.ndarray], rate: int
) -> list[np.ndarray] | None:
    if len(views) < 3 or len(sources) != 3:
        return None
    # One fixed assignment per view for the whole excerpt. Two shifted runs
    # must agree with the independent estimate on every active tile. A single
    # run bleeding a word into a silent slot need not erase a verified speaker.
    aligned = []
    disputes = []
    for view in views:
        norm = np.outer(np.linalg.norm(sources, axis=1), np.linalg.norm(view, axis=1))
        corr = (sources @ view.T) / np.maximum(1e-12, norm)
        order = max(
            permutations(range(3)),
            key=lambda o: min(corr[i, j] for i, j in enumerate(o)),
        )
        match = corr[:, list(order)]
        if (
            np.min(np.diag(match)) < 0.90
            or np.max(abs(match[~np.eye(3, dtype=bool)])) > 0.20
        ):
            return None
        ordered = view[list(order)]
        aligned.append(ordered)
        disputes.append(disputed_tiles(sources, ordered, rate))
    if np.any(np.sum(disputes, axis=0) * 2 >= len(views)):
        return None
    return aligned


def explains_mixture(x: np.ndarray, sources: np.ndarray, rate: int) -> bool:
    width = round(0.32 * rate)

    def energy(z):
        return (np.pad(z, (0, -len(z) % width)).reshape(-1, width) ** 2).sum(axis=1)

    power = energy(x)
    rem = energy(x - sources.sum(axis=0))
    return bool(
        rem.sum() <= 0.04 * power.sum()
        and np.all(rem <= 0.09 * np.maximum(power, 0.01 * power.max()))
    )
