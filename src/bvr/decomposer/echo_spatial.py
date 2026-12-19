"""Require the stereo difference to be compatible with the proposed direct voices and echoes."""

from __future__ import annotations

import numpy as np

from .echo_evidence import source_matrix


def spatial_fit(side, parts, path, rate):
    voices = [c.audio for c in parts]
    width = len(voices) * (1 + len(path.taps))
    gram = np.zeros((width, width))
    cross = np.zeros(width)
    power = []
    moments = []
    for lo in range(0, len(side), rate):
        hi = min(len(side), lo + rate)
        m = source_matrix(voices, path, lo, hi).astype(float)
        y = side[lo:hi].astype(float)
        local = m @ m.T
        v = m @ y
        gram += local
        cross += v
        power.append(y @ y)
        moments.append((local, v))
    coef = np.linalg.lstsq(gram, cross, rcond=1e-8)[0]
    ener = np.asarray(power)
    err = np.array(
        [
            t - 2 * coef @ v + coef @ m @ coef
            for (m, v), t in zip(moments, ener, strict=True)
        ]
    )
    return err.sum() <= 0.33**2 * ener.sum() and not np.any(
        (ener > 0.05 * ener.max()) & (err > 0.55**2 * ener)
    )
