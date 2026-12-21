"""Fit a remaining copy of already verified dialogue without moving the competing voice."""

from itertools import pairwise

import numpy as np
from scipy.signal import istft, stft


def _remove_rival(z: np.ndarray, rival: np.ndarray) -> np.ndarray | None:
    halves = [(z[:, k::2], rival[:, k::2]) for k in (0, 1)]
    if min(a.shape[1] for a, _ in halves) < 3:
        return None
    coeffs = [
        np.vdot(b, a) / max(1.0e-10, float(np.vdot(b, b).real)) for a, b in halves
    ]
    clean = z.copy()
    if abs(coeffs[0] - coeffs[1]) < 0.35 and max(abs(q) for q in coeffs) <= 2:
        for k, h in enumerate(reversed(coeffs)):
            clean[:, k::2] -= h * rival[:, k::2]
    return clean if np.linalg.norm(clean) >= 0.15 * np.linalg.norm(z) else None


def supported_copy(
    candidate: np.ndarray,
    song: np.ndarray,
    mix_residual: np.ndarray,
    spoken: np.ndarray,
    rival: np.ndarray,
) -> np.ndarray:
    """Estimate on alternate STFT frames; apply each fit only to its held-out frames."""
    spec = lambda z: stft(z, nperseg=512, noverlap=384)[2]
    lane, *views = map(spec, (candidate, song, mix_residual, spoken, rival))
    change = np.zeros_like(lane)
    bands = (1, 5, 10, 17, 27, 43, 68, 100, 144, 200, 257)
    for start in range(0, lane.shape[1], 20):
        for low, high in pairwise(bands):
            region = slice(low, high), slice(start, start + 20)
            z = _remove_rival(lane[region], views[-1][region])
            if z is None:
                continue
            gains = []
            for parity in (0, 1):
                ref = z[:, parity::2]
                power = float(np.vdot(ref, ref).real)
                if power < 1.0e-9:
                    break
                other = [a[region][:, parity::2] for a in views]
                dots = np.array([np.vdot(ref, a) for a in other])
                coherence = dots / np.maximum(
                    1.0e-10,
                    np.sqrt(power) * np.array([np.linalg.norm(a) for a in other]),
                )
                in_song, in_mix, in_voice, in_rival = coherence
                # A copy must be in phase in the song AND original mix residual.
                # Shared pitch alone does not establish which voice it belongs to.
                if (
                    in_song.real < 0.60
                    or in_mix.real < 0.16
                    or abs(in_voice) < 0.35
                    or abs(in_rival) >= abs(in_voice)
                ):
                    break
                gains.append(min(1.0, float(dots[:2].real.min() / power)))
            if len(gains) == 2 and abs(gains[0] - gains[1]) < 0.30:
                for parity, gain in enumerate(reversed(gains)):
                    change[region][:, parity::2] = gain * z[:, parity::2]
    moved = istft(change, nperseg=512, noverlap=384)[1][: len(spoken)].astype("float32")
    moved[spoken == 0] = 0
    return moved
