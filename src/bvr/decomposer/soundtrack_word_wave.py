"""Estimate a brief word in a sung stem using local splits of the stem and original mix."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .sung_evidence import correlation


def local_word(engine, voice, mixture, guide, competitor, core):
    choices = []
    for source in (voice, mixture):
        for count, model in ((2, engine._pair_separator), (3, engine._wideband)):
            outputs = model.separate(source)
            if outputs is None or len(outputs) != count:
                return None
            ranks = [correlation(y[core], guide[core]) for y in outputs]
            i = int(np.argmax(ranks))
            target = outputs[i]
            rest = sum(
                (y for k, y in enumerate(outputs) if k != i),
                start=np.zeros_like(source),
            )
            choices.append(
                (
                    target,
                    ranks[i],
                    ranks[i] - correlation(target[core], competitor[core]),
                    correlation(rest[core], competitor[core]),
                )
            )
    if any(
        m < 0.65 or margin < 0.18 or rival < 0.65 for _, m, margin, rival in choices[:2]
    ):
        return None
    if min(c[1] for c in choices[2:]) < 0.40 or max(c[2] for c in choices[2:]) < 0.10:
        return None

    def spectrum(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    def invert(z):
        return istft(z, nperseg=512, noverlap=384)[1][: len(voice)].astype("float32")

    smooth = lambda z: uniform_filter(z, size=(3, 5), mode="nearest")
    power = lambda z: np.maximum(1e-12, smooth(abs(z) ** 2))

    def coherence(a, b):
        return smooth((a * b.conj()).real) / np.sqrt(power(a) * power(b))

    def share(a, mix):
        return power(a) / (power(a) + power(mix - a))

    d, t, x, w = [spectrum(c[0]) for c in choices]
    song, wide = spectrum(voice), spectrum(guide)
    agree = np.clip((coherence(d, t) - 0.30) / 0.55, 0, 1) * np.clip(
        (np.maximum(coherence(d, x), coherence(d, w)) - 0.18) / 0.55, 0, 1
    )
    # Suppress bins that the other full-song or local split assigns to the singer.
    confidence = (
        share(d, song) * np.maximum(share(t, song), share(wide, song))
    ) ** 0.25
    return invert(d * agree)[core], invert(d * agree * confidence)[core]
