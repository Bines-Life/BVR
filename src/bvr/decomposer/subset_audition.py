"""Track each pair across disjoint cues, including the intervals on which decoders disagree."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from ..separation import SepFormerSeparator
from ..separation.wideband import WidebandSeparator
from .recursive_four import _narrow, affinity


def _tiles(target: np.ndarray, heard: np.ndarray, rate: int) -> np.ndarray:
    # Fixed-duration, overlapping observations ending AT the boundary: a 10 ms
    # tail after the last hop is not compared with an entire padded syllable.
    n = target.shape[1]
    width = min(n, round(0.22 * rate))
    starts = list(range(0, n - width + 1, max(1, width // 2)))
    if starts[-1] != n - width:
        starts.append(n - width)

    def chunks(signal):
        return np.stack([signal[:, i : i + width] for i in starts], axis=1)

    a, b = chunks(target), chunks(heard)
    ea = (a * a).sum(-1)
    eb = (b * b).sum(-1)
    power = np.maximum(ea, eb)
    active = power > 0.025 * power.max(1, keepdims=True)
    return ~active | (
        ((a * b).sum(-1) > 0.65 * np.sqrt(ea * eb))
        & (np.minimum(ea, eb) > 0.14 * power)
    )


def _assignment(
    target: np.ndarray, raw: np.ndarray, cue: slice
) -> tuple[np.ndarray, np.ndarray]:
    corr = affinity(target[:, cue], raw[:, cue])
    _, order = linear_sum_assignment(-corr)
    return raw[order], corr[:, order]


def _reliable(matrix: np.ndarray) -> np.ndarray:
    diagonal = np.diag(matrix)
    return (diagonal > 0.88) & (np.max(abs(matrix - np.diag(diagonal)), axis=1) < 0.27)


def corroborated_pairs(
    x: np.ndarray,
    y: np.ndarray,
    pair: WidebandSeparator,
    wide: WidebandSeparator,
    narrow: SepFormerSeparator,
    rate: int,
) -> bool:
    # Every pair must occur together in the challenge: subtracting one member
    # of a swapped pair could conceal a mistaken assignment. The residual is
    # always formed from the untouched input, never by summing the targets.
    n = len(y)
    cut = len(x) // 2
    all_pairs = list(combinations(range(n), 2))
    covered: dict[tuple[int, int, int], np.ndarray] = {}
    models: dict[tuple[int, int, int], set[str]] = {}
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(a):
        return sosfiltfilt(sos, a).astype("float32")

    for name, size, decode in [
        ("duet", 2, pair.separate),
        ("wide", 3, wide.separate),
        ("narrow", 3, lambda a: _narrow(narrow, a)),
    ]:
        for group in combinations(range(n), size):
            ids = list(group)
            outside = [k for k in range(n) if k not in group]
            raw = decode(x - y[outside].sum(0))
            target = y[ids]
            if raw is None or raw.shape != target.shape or not np.isfinite(raw).all():
                return False
            if name == "narrow":
                raw = low(raw)
                target = low(target)
            for direction, (cue, test) in enumerate(
                [
                    (slice(None, cut), slice(cut, None)),
                    (slice(cut, None), slice(None, cut)),
                ]
            ):
                heard, mat = _assignment(target, raw, cue)
                ref = target[:, test]
                observed = heard[:, test]
                stable = _reliable(mat) & _reliable(affinity(ref, observed))
                agreement = _tiles(ref, observed, rate)
                for i, j in combinations(range(size), 2):
                    if not (stable[i] and stable[j]):
                        continue
                    key = (ids[i], ids[j], direction)
                    models.setdefault(key, set()).add(name)
                    # Only globally assigned estimates may testify about a tile;
                    # the other person's actual waveform must also be present.
                    ok = agreement[i] & agreement[j]
                    covered[key] = covered.get(key, np.zeros_like(ok)) | ok
    return all(
        len(models.get((i, j, d), ())) >= 2 and covered[i, j, d].all()
        for i, j in all_pairs
        for d in (0, 1)
    )
