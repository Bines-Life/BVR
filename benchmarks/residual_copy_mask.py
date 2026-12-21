"""Experimental copy estimate on 16 kHz signals. Not used by the BVR runtime."""

import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d
from scipy.signal import istft, stft

from bvr.audio import normalize_level
from bvr.decomposer.sung_evidence import correlation


def spectrum(x):
    return stft(x, nperseg=512, noverlap=384)[2]


def inverse(z, n):
    return istft(z, nperseg=512, noverlap=384)[1][:n].astype(np.float32)


def smooth(z):
    return uniform_filter(z, (3, 7), mode="nearest")


def power(z):
    return np.maximum(1e-13, smooth(abs(z) ** 2))


def coherence(a, b):
    return smooth((a * b.conj()).real) / np.sqrt(power(a) * power(b))


def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def held_out_coherence(d, b):
    # A frame spans four hops. No sample in the block being scored can also
    # appear in a training frame, even at the first or last block of a clip.
    time = np.arange(d.shape[1])
    out = np.zeros_like(d.real)
    for left in range(0, len(time), 8):
        right = min(left + 8, len(time))
        fit = (time <= left - 4) | (time >= right + 3)
        fit &= (
            (abs(time - (left + right - 1) / 2) <= 27)
            & (time >= 2)
            & (time < len(time) - 2)
        )
        if fit.sum() < 4:
            continue
        a, x = d[:, fit], b[:, fit]
        avg = lambda z: uniform_filter1d(z.mean(axis=1), 5, mode="nearest")
        out[:, left:right] = (
            avg((a * x.conj()).real)
            / np.sqrt(np.maximum(1e-24, avg(abs(a) ** 2) * avg(abs(x) ** 2)))
        )[:, None]
    return out


def copy_estimate(owner, background):
    if (
        len(owner) < 2048
        or np.linalg.norm(background) < np.linalg.norm(owner)
        or correlation(owner, background) < 0.25
    ):
        return None
    d, b = map(spectrum, (owner, background))
    weight = abs(d) ** 2
    local, held = coherence(d, b), held_out_coherence(d, b)
    if min(weight[local > 0.5].sum(), weight[held > 0.4].sum()) < 0.5 * weight.sum():
        return None
    gain = np.clip(1.25 * smooth((d * b.conj()).real) / power(b), 0, 1)
    gain *= ramp(local, 0.30, 0.82) * ramp(held, 0.20, 0.65)
    gain[:4] = 0
    gain[161:] = 0
    z = inverse(b * gain, len(owner))
    z[owner == 0] = 0
    return z if correlation(z, owner) >= 0.35 else None


def verify_copy(engine, owner, bg, estimate, lanes, other_anchor):
    b, d, z = map(spectrum, (bg, owner, estimate))
    u, v = map(spectrum, lanes)
    weight = ramp(coherence(u, v), 0.55, 0.91) * ramp(
        np.minimum(coherence(u, d), coherence(v, d)), 0.50, 0.87
    )
    project = lambda h: np.clip(smooth((h * b.conj()).real) / power(b), 0, 1)
    y = inverse(b * weight * project(z), len(bg))
    y[owner == 0] = 0
    if np.linalg.norm(y) < 0.085 * np.linalg.norm(owner):
        return None
    vec = lambda q: engine._embedder.embed(normalize_level(q), engine.sample_rate)
    anchor = vec(other_anchor)
    sim = vec(y) @ anchor
    if sim < 0.20 or sim < vec(owner) @ anchor - 0.12:
        return None
    gain = np.minimum(project(spectrum(y)), 0.45 * np.sqrt(power(d) / power(b)))
    moved = inverse(b * gain, len(bg))
    moved[owner == 0] = 0
    return moved
