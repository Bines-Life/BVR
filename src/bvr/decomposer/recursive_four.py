"""Test four or five sources by independently recovering all of their three-person subsets."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from ..separation import SepFormerSeparator
from ..separation.wideband import WidebandSeparator
from .shift_consensus import disputed_tiles


def affinity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm
    return (a @ b.T) / np.maximum(1e-12, np.outer(norm(a, axis=1), norm(b, axis=1)))


def _narrow(separator: SepFormerSeparator, audio: np.ndarray) -> np.ndarray | None:
    raw = np.asarray(separator.separate(audio))
    if raw.shape != (3, len(audio)) or not np.isfinite(raw).all():
        return None
    gains, _, rank, _ = np.linalg.lstsq(raw.T.astype(float), audio, rcond=None)
    return (raw * gains[:, None]).astype("float32") if rank == 3 else None


def aligned_subset(
    x: np.ndarray,
    sources: np.ndarray,
    ids: list[int],
    separate: Callable,
    compare: Callable,
    minimum: float,
) -> np.ndarray | None:
    outside = [i for i in range(len(sources)) if i not in ids]
    raw = separate(x - sources[outside].sum(axis=0))
    if raw is None or raw.shape != (len(ids), len(x)) or not np.isfinite(raw).all():
        return None
    corr = affinity(compare(sources[ids]), compare(raw))
    rows, slots = linear_sum_assignment(-corr)
    return raw[slots] if np.min(corr[rows, slots]) >= minimum else None


def _exclusions(
    x: np.ndarray,
    sources: np.ndarray,
    separate: Callable[[np.ndarray], np.ndarray | None],
    compare: Callable[[np.ndarray], np.ndarray],
    minimum: float,
    *,
    size: int = 3,
) -> np.ndarray | None:
    """Re-estimate each subset from the original mixture minus its competitors."""
    rows: list[list[np.ndarray]] = [[] for _ in sources]
    count = len(sources)
    for excluded in combinations(range(count), count - size):
        others = [k for k in range(count) if k not in excluded]
        aligned = aligned_subset(x, sources, others, separate, compare, minimum)
        if aligned is None:
            return None
        for k, v in zip(others, aligned, strict=True):
            rows[k].append(v)
    return np.asarray(rows)


def recursive_images(
    x: np.ndarray,
    guides: np.ndarray,
    wide: WidebandSeparator,
    narrow: SepFormerSeparator,
    rate: int,
    *,
    count: int = 4,
) -> np.ndarray | None:
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(a: np.ndarray) -> np.ndarray:
        return sosfiltfilt(sos, a).astype("float32")

    def independent(a: np.ndarray) -> np.ndarray | None:
        return _narrow(narrow, a)

    if count not in (4, 5):
        return None
    remaining = x
    seeds: list[np.ndarray] = []
    for k in range(count - 3):
        primary, witness = wide.separate(remaining), independent(remaining)
        if primary is None or witness is None:
            return None
        pool = guides if not seeds else np.concatenate((guides, primary))
        if seeds:
            pool = pool[abs(affinity(pool, np.stack(seeds))).max(1) < 0.28]
        if not len(pool):
            return None
        old = low(pool)
        strength = np.minimum(
            affinity(old, low(primary)).max(1), affinity(old, low(witness)).max(1)
        )
        if strength.max() < (0.80 if count == 5 and k == 0 else 0.85):
            return None
        anchor = pool[int(np.argmax(strength))]
        seeds.append(anchor)
        remaining = remaining - anchor
    rest = wide.separate(remaining)
    if rest is None:
        return None
    y = np.stack([*seeds, *rest])
    norm = np.linalg.norm
    # A silent spare slot or a badly matched residual is not another speaker.
    # Require progressively stronger waveform matches as the estimates settle.
    minima = (0.50, 0.75, 0.88, 0.93) if count == 4 else (0.30, 0.55, 0.80, 0.85)
    for minimum in minima:
        if np.min(norm(y, axis=1)) < 0.08 * norm(x):
            return None
        views = _exclusions(x, y, wide.separate, lambda a: a, minimum)
        if views is None:
            return None
        y = np.median(views, axis=1)

    # The separate model never sees the proposed target in isolation. It must
    # recover that target alongside every combination of two competitors.
    views = _exclusions(x, y, independent, low, 0.90)
    if views is None:
        return None
    base = low(y)
    disputes = [disputed_tiles(base, low(v), rate) for v in views.transpose(1, 0, 2)]
    # Six different triples contain each voice in the five-person hypothesis.
    # Repeated disagreement on even one local tile vetoes it.
    if np.any(np.sum(disputes, axis=0) > (1 if count == 5 else 0)):
        return None
    # Use the independent median only in its measured band. All higher frequencies
    # come from the 16 kHz separator. Unaccounted energy remains in the background.
    return y + low(np.median(views, axis=1) - y)
