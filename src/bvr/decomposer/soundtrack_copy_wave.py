"""Check for a second copy of existing dialogue in the *remaining* sung audio."""

from itertools import pairwise

import numpy as np
from scipy.signal import istft, stft

from .sung_evidence import correlation


def corroborated(prior, song, rival, rate):
    """Can prior and rival predict the song on frames not used to fit either gain?"""
    frames = np.arange(len(prior)) // max(1, round(0.04 * rate)) % 2 == 0
    for m in (frames, ~frames):
        d, s, n = prior[m], song[m], rival[m]
        dv, sv, nv = prior[~m], song[~m], rival[~m]
        gain = np.linalg.lstsq(np.stack([d, n], 1), s, rcond=None)[0]
        only = sv - nv * (n @ s / max(1e-10, n @ n))
        both = sv - gain[0] * dv - gain[1] * nv
        norm = max(1e-9, np.linalg.norm(sv))
        p = max(1e-10, d @ d)
        if (
            correlation(n - d * (d @ n / p), s - d * (d @ s / p)) <= 0.45
            or gain[0] * np.linalg.norm(dv) / norm <= 0.12
            or gain[1] * np.linalg.norm(nv) / norm <= 0.20
            or 1 - (both @ both) / max(1e-9, only @ only) <= 0.025
        ):
            return False
    return True


def _cos(a, b):
    return np.vdot(a, b).real / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b))


def _gain(prior, song, wet, target, rival):
    if (
        _cos(target, prior) <= max(0.33, _cos(rival, prior) + 0.04)
        or _cos(target, song) < 0.22
        or _cos(target, wet) < 0.04
    ):
        return None
    return np.clip(
        np.vdot(target, song).real / max(1e-12, np.vdot(target, target).real), 0, 1
    )


def conform_to_song(prior, song, wet, target, rival):
    """Estimate the copy from the split, then retain only energy present in the song."""

    def spectrum(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    def invert(z):
        return istft(z, nperseg=512, noverlap=384)[1][: len(prior)].astype("float32")

    spectra = [spectrum(z) for z in (prior, song, wet, target, rival)]
    image = np.zeros_like(spectra[1])
    for i in range(0, image.shape[1], 32):
        for lo, hi in pairwise((0, 6, 15, 35, 72, 140, 257)):
            box = (slice(lo, hi), slice(i, i + 32))
            tiles = [z[box] for z in spectra]
            if tiles[0].shape[1] < 6:
                continue
            gains = [_gain(*(z[:, j::2] for z in tiles)) for j in (0, 1)]
            if None in gains or abs(gains[0] - gains[1]) > 0.28:
                continue
            for j, g in enumerate(reversed(gains)):
                image[box][:, j::2] = g * tiles[3][:, j::2]
    # Use the phase of the actual residual; never synthesize new dialogue from prior.
    s = spectra[1]
    mask = np.clip(
        (spectrum(invert(image)) * s.conj()).real / (abs(s) ** 2 + 1e-12), 0, 1
    )
    return invert(s * mask)
