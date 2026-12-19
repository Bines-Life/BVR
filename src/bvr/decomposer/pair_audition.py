"""Identify two voices from separate cues, then test that assignment on unheard speech."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..separation.wideband import WidebandSeparator
from .recursive_four import affinity
from .shift_consensus import disputed_tiles


def _response(
    raw: np.ndarray | None,
    a: np.ndarray,
    b: np.ndarray,
    gap: int,
    pair: np.ndarray,
    target: np.ndarray,
    rate: int,
) -> np.ndarray | None:
    """Choose the permutation solely from the two cues, never from the test half."""
    if (
        raw is None
        or raw.shape != (2, len(a) + len(b) + 2 * gap + len(pair))
        or not np.isfinite(raw).all()
    ):
        return None
    powers = np.array([a @ a, b @ b])
    if powers.min() < 1e-9:
        return None
    cues = (
        np.stack(
            [raw[:, : len(a)] @ a, raw[:, len(a) + gap : len(a) + gap + len(b)] @ b]
        )
        / powers[:, None]
    )
    i, j = linear_sum_assignment(-cues)
    own, other = cues[i, j], cues[i, 1 - j]
    if np.min(own) < 0.88 or np.max(abs(other)) > 0.12:
        return None
    heard = raw[j, -len(pair) :]
    corr = affinity(target, heard)
    if (
        min(corr[0, 0], corr[1, 1]) < 0.92
        or max(abs(corr[0, 1]), abs(corr[1, 0])) > 0.22
        or np.any(disputed_tiles(target, heard, rate))
    ):
        return None
    return heard


def pair_auditions(
    x: np.ndarray, sources: np.ndarray, separator: WidebandSeparator, rate: int
) -> np.ndarray | None:
    """One independently estimated full-duration image per speaker and rival."""
    n = len(x)
    cut = n // 2
    gap = np.zeros(round(0.075 * rate), dtype=np.float32)
    rows: list[list[np.ndarray]] = [[] for _ in sources]
    for i, j in combinations(range(len(sources)), 2):
        excluded = [k for k in range(len(sources)) if k not in (i, j)]
        pair = x - sources[excluded].sum(0)
        # Reverse cue order along with enrollment/test times. Each output slot
        # must respond to the same person on both sides of the cut.
        halves = []
        for indices, cue, test in (
            ([i, j], slice(None, cut), slice(cut, None)),
            ([j, i], slice(cut, None), slice(None, cut)),
        ):
            a, b = sources[indices, cue]
            raw = separator.separate(np.concatenate((a, gap, b, gap, pair[test])))
            heard = _response(
                raw, a, b, len(gap), pair[test], sources[indices, test], rate
            )
            if heard is None:
                return None
            halves.append(heard)
        rows[i].append(np.concatenate((halves[1][1], halves[0][0])))
        rows[j].append(np.concatenate((halves[1][0], halves[0][1])))
    return np.asarray(rows)
