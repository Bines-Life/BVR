"""Use independent full-band and narrow-band estimates on the identified speakers."""

from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from .recursive_four import _narrow, affinity
from .turn_observation import follow_cues, solo_masks


def turn_images(engine, x, support):
    rate = engine.sample_rate
    wide = engine._wideband if len(support) == 3 else engine._pair_separator
    raw = wide.separate(x)
    if raw is None:
        return None
    anchors = solo_masks(support)
    a = follow_cues(x, raw, anchors, rate)
    if a is None:
        return None
    raw = _narrow(engine._blind_separator, x)
    if raw is None:
        return None
    b = follow_cues(x, raw, anchors, rate)
    if b is None:
        return None
    sos = butter(5, 3300, fs=rate, output="sos")
    al, bl = sosfiltfilt(sos, np.stack((a, b))).astype("float32")
    # Check the simultaneous words themselves. Good matches on solo turns
    # alone could be produced by slicing the original mix three ways.
    overlap = (support > 0.5).sum(0) >= 2
    for i in range(len(support)):
        use = overlap & (support[i] > 0.5)
        mat = affinity(al[i : i + 1, use], bl[:, use])[0]
        if mat[i] < 0.76 or mat[i] - max(abs(np.delete(mat, i))) < 0.28:
            return None
    y = a + 0.45 * (bl - al)
    # Remove weak leakage outside assigned activity. Keep a strong syllable
    # even if the local segmentation missed its onset or tail.
    width = 2 * round(rate * 0.02) + 1
    observed = uniform_filter1d((support > 0).astype("float32"), width, axis=1)
    power = uniform_filter1d(y * y, width // 2 + 1, axis=1).clip(0)
    mixture_power = uniform_filter1d(x * x, width // 2 + 1).clip(0)
    strong = (power > 0.025 * mixture_power) & (
        power > 0.001 * power.max(axis=1, keepdims=True)
    )
    y *= np.maximum(observed, uniform_filter1d(strong.astype("float32"), width, axis=1))
    # A distant talker's syllable can leak into a completely absent person.
    # Cut only beyond a collar on both sides of every observed turn. A lost
    # phrase will subsequently fail local reconstruction or guide coverage.
    collar = 2 * round(0.32 * rate) + 1
    nearby = maximum_filter1d((support > 0).astype("float32"), collar, axis=1)
    y *= uniform_filter1d(nearby, width // 2 + 1, axis=1)
    return y


def locally_swapped(
    target: np.ndarray, heard: np.ndarray, overlap: np.ndarray, rate: int
) -> bool:
    """A good whole-track match must not hide two clearly exchanged syllables."""
    width = round(0.24 * rate)
    last = len(overlap) - width
    if last < 0:
        return False
    starts = list(range(0, last + 1, width // 2))
    if starts[-1] != last:
        starts.append(last)
    for lo in starts:
        sl = slice(lo, lo + width)
        both = overlap[sl]
        if both.sum() < width // 2:
            continue
        a, b = target[:, sl][:, both], heard[:, sl][:, both]
        power = (a * a).sum(1)
        if min(power) <= max(1e-9, 0.025 * max(power)):
            continue
        corr = affinity(a, b)
        cross = corr[[0, 1], [1, 0]]
        if (cross > 0.75).all() and (cross - np.diag(corr) > 0.20).all():
            return True
    return False


def check_pairs(engine, x, y, support):
    rate = engine.sample_rate
    for i, j in combinations(range(len(y)), 2):
        ids = [i, j]
        outside = [k for k in range(len(y)) if k not in ids]
        raw = engine._pair_separator.separate(x - y[outside].sum(0))
        if raw is None or raw.shape != (2, len(x)) or not np.isfinite(raw).all():
            return False
        target = y[ids]
        whole = affinity(target, raw)
        _, order = linear_sum_assignment(-whole)
        heard = raw[order]
        tests = [whole[:, order]]
        ov = (support[i] > 0.5) & (support[j] > 0.5)
        if ov.sum() >= 0.25 * rate:
            if locally_swapped(target, heard, ov, rate):
                return False
            tests.append(affinity(target[:, ov], heard[:, ov]))
        for mat in tests:
            own = np.diag(mat)
            rival = abs(mat[[0, 1], [1, 0]])
            if np.min(own) < 0.75 or np.min(own - rival) < 0.27:
                return False
    return True
