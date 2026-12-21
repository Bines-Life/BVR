"""Measure the singer component already present on a speaker bus."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..audio import normalize_level
from .boundary_identity import _flanks
from .sung_evidence import correlation, scores


def split_with_roles(engine, signal, reader, singer, model, alternate):
    """Identify both sources on disjoint flanks. Neither prompt enters the scored center."""
    w = round((1.37 if alternate else 1.15) * engine.sample_rate)
    a = _flanks(reader, w, len(signal), 0.41 if alternate else 0.17)
    b = _flanks(singer, w, len(signal), 0.70 if alternate else 0.50) * (
        1.12 if alternate else 0.85
    )
    mid = normalize_level(signal)
    source = a + b
    source[w:-w] = mid
    outputs = model.separate(source)
    if outputs is None or len(outputs) != (3 if alternate else 2):
        return None
    ranks = np.array(
        [
            [
                [correlation(y[sl], z[sl]) for z in (a, b)]
                for sl in (slice(0, w), slice(-w, None))
            ]
            for y in outputs
        ]
    )
    ids = ranks.mean(1).argmax(0)
    if ids[0] == ids[1] or any(
        ranks[i, :, k].min() < 0.55
        or (ranks[i, :, k] - ranks[i, :, 1 - k]).min() < 0.15
        for k, i in enumerate(ids)
    ):
        return None
    gain = np.linalg.norm(signal) / max(1e-10, np.linalg.norm(mid))
    return tuple(outputs[i, w:-w] * gain for i in ids)


def shared_singer(prior, roles):
    def spectrum(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    def smooth(z):
        return uniform_filter(z, size=(3, 5), mode="nearest")

    h = spectrum(prior)
    power = np.maximum(1e-14, smooth(abs(h) ** 2))
    masks = []
    for voice, singer in roles:
        u, v = spectrum(voice), spectrum(singer)
        spoken, sung = [np.maximum(1e-14, smooth(abs(q) ** 2)) for q in (u, v)]
        phase = np.clip(smooth((v * h.conj()).real) / power, 0, 1)
        masks.append(phase * sung / (spoken + sung))
    return istft(h * np.min(masks, axis=0), nperseg=512, noverlap=384)[1][
        : len(prior)
    ].astype("float32")


def sung_parts(engine, part):
    """A singer may speak mid-phrase. Verify the mode of delivery locally as well as identity."""
    r = engine.sample_rate
    n = len(part)
    width = min(n, round(1.6 * r))
    step = width // 3
    spots = sorted({*range(0, n - width + 1, step), n - width})
    shape = np.hanning(width).astype("float32")
    mask = np.zeros(n, "float32")
    for k in spots:
        q = part[k : k + width]
        if np.linalg.norm(q) < 0.10 * np.linalg.norm(part):
            continue
        t = scores(engine, q)
        if t["singing"] >= max(0.25, t["speech"] + 0.10):
            mask[k : k + width] = np.maximum(mask[k : k + width], shape)
    return part * mask
