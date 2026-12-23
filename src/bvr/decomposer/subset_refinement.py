"""Refine simultaneous speech using independent two- and three-source residuals."""

from collections.abc import Callable, Iterator

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from ..separation import SepFormerSeparator
from ..separation.wideband import WidebandSeparator
from .recursive_four import _exclusions, _narrow, affinity, aligned_subset
from .speech_projection import project_speech


def seed_images(
    mix: np.ndarray,
    count: int,
    separate: Callable[[np.ndarray], np.ndarray | None],
    pair: WidebandSeparator,
    low: Callable[[np.ndarray], np.ndarray],
    rate: int,
) -> np.ndarray | None:
    remaining = mix
    seeds = []
    # Give a potential anchor two different time origins AND a separately
    # trained two-person model. No reference speaker or initial track is used.
    for _ in range(count - 3):
        a = separate(remaining)
        # Off the encoder stride; zero padding does not wrap speech across the cut.
        shift = round(0.2363 * rate)
        shifted = separate(np.pad(remaining, (shift, round(0.1676 * rate))))
        other = pair.separate(remaining)
        if a is None or shifted is None or other is None:
            return None
        base = low(a)
        corr = affinity(base, low(shifted[:, shift : shift + len(mix)]))
        idx, slots = linear_sum_assignment(-corr)
        repeats = corr[idx, slots]
        witness = affinity(base, low(other)).max(1)
        k = int(np.argmax(repeats * witness))
        if repeats[k] < 0.85 or witness[k] < 0.68:
            return None
        seed = project_speech(remaining, list(a), rate)[k]
        seeds.append(seed)
        remaining = remaining - seed
    rest = separate(remaining)
    return (
        None
        if rest is None
        else np.stack([*seeds, *project_speech(remaining, list(rest), rate)])
    )


def _estimate(
    mix: np.ndarray,
    y: np.ndarray,
    size: int,
    decode: Callable[[np.ndarray], np.ndarray | None],
    compare: Callable[[np.ndarray], np.ndarray],
    floor: float,
    rotation: int | None,
) -> np.ndarray | None:
    if rotation is None:
        rows = _exclusions(mix, y, decode, compare, floor, size=size)
        return None if rows is None else np.median(rows, axis=1)
    # Cover each person at least once in each band without evaluating every
    # combination while the provisional signals are still far from converged.
    order = np.roll(np.arange(len(y)), rotation).tolist()
    views: list[list[np.ndarray]] = [[] for _ in y]
    for i in range(0, len(y), size):
        group = (order + order)[i : i + size]
        raw = aligned_subset(mix, y, group, decode, compare, floor)
        if raw is None:
            return None
        for k, signal in zip(group, raw, strict=True):
            views[k].append(signal)
    return np.stack([np.mean(rows, axis=0) for rows in views])


def refine_subsets(
    mix: np.ndarray,
    count: int,
    narrow: SepFormerSeparator,
    pair: WidebandSeparator,
    rate: int,
) -> Iterator[np.ndarray]:
    """Each estimate must reappear with every combination of one and two rivals."""
    if count not in (4, 5):
        return
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(v):
        return sosfiltfilt(sos, v).astype("float32")

    def separate(x):
        return _narrow(narrow, x)

    y = seed_images(mix, count, separate, pair, low, rate)
    if y is None:
        return
    # Early comparisons only rule out clearly different source assignments.
    # Later ones require all pairs and all triples to settle on the same voices.
    for epoch, floor in enumerate((0.22, 0.40, 0.65, 0.80, 0.86, 0.90, 0.90, 0.90)):
        if np.min(np.linalg.norm(y, axis=1)) < 0.065 * np.linalg.norm(mix):
            return
        rotation = epoch if epoch < 5 else None
        lo = _estimate(mix, y, 3, separate, low, floor, rotation)
        if lo is None:
            return
        hi = _estimate(mix, y, 2, pair.separate, lambda a: a, floor, rotation)
        if hi is None:
            return
        # Each residual contains the whole unexplained mixture. Across all
        # k-person subsets every source participates in k/count of the solves;
        # undamped additions would count the same error count/k times.
        delta = hi - y
        y = y + (2 / count) * (delta - low(delta)) + (3 / count) * low(lo - y)
        if epoch in (4, 6, 7):
            gains, _, rank, _ = np.linalg.lstsq(y.T.astype(float), mix, rcond=None)
            if rank != count or not np.all((gains > 0.75) & (gains < 1.3)):
                return
            calibrated = (y * gains[:, None]).astype("float32")
            if epoch == 4:
                y = calibrated  # Restore mixture levels before using all subsets.
            else:
                yield calibrated
