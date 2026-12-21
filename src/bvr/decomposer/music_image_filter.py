"""Recover full-band speech and accompaniment from three independently guided images."""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft


def _stable_pan(
    mid: np.ndarray, side: np.ndarray, fraction: np.ndarray, top_bin: int
) -> float | None:
    """Estimate one source's side/mid ratio where its magnitude guide dominates."""
    x, y = mid[2:top_bin], side[2:top_bin]
    use = (fraction[2:top_bin] > 0.80) & (
        np.abs(x) > max(1e-10, 0.001 * float(np.max(np.abs(x))))
    )
    if not np.any(use):
        return None
    v = y[use] / x[use]
    weight = abs(x[use])
    real = abs(v.imag) < 0.08
    edges = np.linspace(-1.025, 1.025, 42)
    mass, _ = np.histogram(v.real[real], edges, weights=weight[real])
    centers = (edges[:-1] + edges[1:]) / 2
    peak = centers[np.argmax(np.convolve(mass, np.ones(3), "same"))]
    close = abs(v - peak) < 0.10
    if close.sum() < 12 or weight[close].sum() < 0.55 * weight.sum():
        return None
    near = v[close].real
    order = np.argsort(near)
    cumulative = weight[close][order].cumsum()
    return float(near[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def filter_music_images(
    mix: np.ndarray,
    side: np.ndarray | None,
    guides: np.ndarray,
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    rate: int,
) -> tuple[list[np.ndarray], bool]:
    """Guides are ordered speech A, speech B, bed; their peaks need not be normalized."""
    size = 1024
    hop = size // 4

    def spectrum(x):
        return stft(x, fs=rate, nperseg=size, noverlap=size - hop)[2]

    x = spectrum(mix)
    g = np.stack([spectrum(s) for s in guides])
    p = abs(g) ** 2
    # SepFormer operates at 8 kHz. Above its passband use the full-band music
    # estimate and split vocal energy by the two voices' local upper-band levels.
    lo, hi, cut = [round(hz * size / rate) for hz in (2100, 3600, 3700)]
    upper = p[:2, lo:hi].sum(axis=1)
    share = upper / (upper.sum(axis=0) + 1e-18)
    p[:2, cut:] = share[:, None, :] * abs(spectrum(vocals)[cut:]) ** 2
    p[2] = np.maximum(p[2], abs(spectrum(accompaniment)) ** 2)
    # At unclaimed bins the default destination is background, never a speaker.
    p[2] += 1e-16
    fraction = p / p.sum(axis=0)
    spatial = False
    if side is not None:
        y = spectrum(side)
        pans = [_stable_pan(x, y, f, cut) for f in fraction]
        if all(pan is not None for pan in pans):
            q = np.asarray(pans, dtype=np.float64)[:, None, None]
            if np.min(np.diff(np.sort(q[:, 0, 0]))) >= 0.18:
                # Each image has steering vector (1, pan) in mid/side. The
                # two-channel Wiener solution uses the observed side as a second
                # constraint; regularization bounds near-singular bins.
                mean = (q * fraction).sum(axis=0)
                variance = (fraction * (q - mean) ** 2).sum(axis=0)
                images = fraction * (
                    x + (q - mean) * (y - mean * x) / (variance + 1e-4)
                )
                spatial = True
    if not spatial:
        # Preserve the separator's estimated phase. Distribute only the part
        # missing from the sum, including frequencies above 4 kHz.
        images = g + fraction * (x - g.sum(axis=0))
    result = [
        istft(z, fs=rate, nperseg=size, noverlap=size - hop)[1][: len(mix)].astype(
            np.float32
        )
        for z in images[:2]
    ]
    result.append(mix - result[0] - result[1])
    return result, spatial
