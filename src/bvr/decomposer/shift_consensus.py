"""Find source groups that survive changes to a blind separator's time origin."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .context import _DecomposerContext

# The model always returns three streams. These are partitions of the streams,
# not assumed speaker counts. A split speaker can occupy different slots on
# different runs; a stable sum matters more than the original slot number.
_GROUPS = {
    3: (((0,), (1,), (2,)),),
    2: (((0,), (1, 2)), ((1,), (0, 2)), ((2,), (0, 1))),
}


def separation_views(engine: _DecomposerContext, x: np.ndarray) -> list[np.ndarray]:
    sep = engine._blind_separator
    if sep is None:
        return []
    views = []
    for seconds in (0.0, 0.213, 0.437):
        shift = round(seconds * engine.sample_rate)
        # Use silence, never a circular shift that splices the end onto the start.
        context = np.pad(x, (shift, round(0.45 * shift))) if shift else x
        streams = sep.separate(context)
        if len(streams) != 3 or any(len(s) != len(context) for s in streams):
            return []
        raw = np.column_stack([s[shift : shift + len(x)] for s in streams]).astype(
            float
        )
        if not np.isfinite(raw).all():
            return []
        gains, _, rank, _ = np.linalg.lstsq(raw, x, rcond=None)
        if rank < 1 or not np.all(np.isfinite(gains)):
            return []
        views.append((raw * gains).T.astype("float32"))
    return views


def _groups(raw: np.ndarray, count: int, reference_norm: float) -> list[np.ndarray]:
    result = []
    for grouping in _GROUPS[count]:
        arr = np.stack([raw[list(indices)].sum(axis=0) for indices in grouping])
        norm = np.linalg.norm(arr, axis=1)
        if np.min(norm) > 0.10 * reference_norm:
            result.append(arr)
    return result


def disputed_tiles(a: np.ndarray, b: np.ndarray, rate: int) -> np.ndarray:
    # A good whole-clip correlation can hide a lost or exchanged phrase.
    size = max(1, round(0.32 * rate))
    n = a.shape[1]
    pad = (-n) % size
    x, y = (np.pad(z, ((0, 0), (0, pad))).reshape(len(z), -1, size) for z in (a, b))
    ex, ey = (np.sum(z * z, axis=-1) for z in (x, y))
    energy = np.maximum(ex, ey)
    active = energy > 0.025 * energy.max(axis=1, keepdims=True)
    cross = (x * y).sum(axis=-1)
    bad = (cross < 0.65 * np.sqrt(ex * ey)) | (np.minimum(ex, ey) < 0.14 * energy)
    return active & bad


def _local_agreement(a: np.ndarray, b: np.ndarray, rate: int) -> bool:
    return not np.any(disputed_tiles(a, b, rate))


def stable_groups(
    views: list[np.ndarray], x: np.ndarray, count: int, rate: int
) -> list[np.ndarray]:
    """Return aligned average images, best worst-source agreement first."""
    return [
        np.mean(group, axis=0) for group in stable_observations(views, x, count, rate)
    ]


def stable_observations(
    views: list[np.ndarray], x: np.ndarray, count: int, rate: int
) -> list[list[np.ndarray]]:
    """Retain the individual aligned estimates for checking short events."""
    if len(views) < 2:
        return []
    norm = float(np.linalg.norm(x))
    choices = [_groups(v, count, norm) for v in views]
    if not all(choices):
        return []
    options = []
    for first in choices[0]:
        matches = [first]
        weakest = 1.0
        for variants in choices[1:]:
            best_score = -1.0
            best = None
            for other in variants:
                corr = (first @ other.T) / np.maximum(
                    1e-12,
                    np.outer(
                        np.linalg.norm(first, axis=1), np.linalg.norm(other, axis=1)
                    ),
                )
                for order in permutations(range(count)):
                    score = float(np.min(corr[np.arange(count), list(order)]))
                    if score > best_score:
                        best_score, best = score, other[list(order)]
            if (
                best is None
                or best_score < 0.90
                or not _local_agreement(first, best, rate)
            ):
                break
            matches.append(best)
            weakest = min(weakest, best_score)
        if len(matches) == len(views):
            options.append((weakest, matches))
    return [arr for _, arr in sorted(options, key=lambda item: -item[0])]


def one_dominant_stream(views: list[np.ndarray], x: np.ndarray) -> bool:
    if len(views) < 2:
        return False
    norm = np.linalg.norm(x)
    for view in views:
        sizes = np.linalg.norm(view, axis=1)
        best = int(np.argmax(sizes))
        if sizes[best] < 0.85 * norm or sizes.sum() - sizes[best] > 0.13 * norm:
            return False
        if (view[best] @ x) < 0.90 * sizes[best] * norm:
            return False
    return True
