"""Check whether the actual contents of provisional upper-band tracks survive regrouping."""

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import butter, sosfiltfilt

from .band_ownership import _spec
from .types import _SpeechCandidate


def high_peels(old: list[_SpeechCandidate], rate: int) -> bool:
    # These extra slots were extracted after subtracting a narrow-band front
    # end. An ordinary full-band fifth voice must never enter this reduction.
    if len(old) != 5:
        return False
    count = 0
    for c in old:
        if "voxlock:blind_peel" in c.origins:
            power = abs(_spec(c.audio)) ** 2
            if (
                not power.any()
                or power[round(3200 * 512 / rate) :].sum() < 0.85 * power.sum()
            ):
                return False
            count += 1
        elif not any(s.startswith("sepformer:") for s in c.origins):
            return False
    return count == 2


def _upper_band_agrees(sources: np.ndarray, views: np.ndarray, rate: int) -> bool:
    # A full-band comparison can pass when an unrelated sibilant is added to
    # the loudest reader. For a count reduction, every independent rival must
    # reproduce the salient upper band on that same reader, in phase.
    sos = butter(6, 3500, fs=rate, btype="highpass", output="sos")
    high = sosfiltfilt(sos, sources)
    heard = sosfiltfilt(sos, views)
    norm = np.linalg.norm
    a = norm(high, axis=-1)[:, None]
    b = norm(heard, axis=-1)
    audible = np.maximum(a, b) > 0.01 * norm(sources, axis=-1)[:, None]
    correlation = (heard * high[:, None]).sum(-1) / np.maximum(a * b, 1e-12)
    # At least two thirds of the upper-band power must be explained.
    return bool(np.all(~audible | (correlation > np.sqrt(2 / 3))))


def retains_guides(
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    sources: np.ndarray,
    views: np.ndarray,
    rate: int,
) -> bool:
    if not _upper_band_agrees(sources, views, rate):
        return False

    # A whole-track fit fails on peeled syllables because their gain varies
    # in time and frequency. Estimate the transfer from *neighboring* bins;
    # the bin being predicted is withheld even at a file boundary.
    x = _spec(mix)
    kernel = np.ones((3, 5), dtype="float32")
    kernel[1, 2] = 0
    kernel /= kernel.sum()

    def neighbor(a):
        return convolve(a, kernel, mode="constant")

    power = np.maximum(1e-12, neighbor(abs(x) ** 2))

    # Three partitions of the four speakers into two disjoint pairs. Each
    # reconstruction uses only the audio after the corresponding cues.
    def image(i, j):
        return views[i, [k for k in range(4) if k != i].index(j)]

    signals = [sources.sum(0)]
    for rival in (1, 2, 3):
        c, d = (i for i in (1, 2, 3) if i != rival)
        signals.append(image(0, rival) + image(rival, 0) + image(c, d) + image(d, c))
    observed = [x, *[_spec(s) for s in signals]]

    # Protect quiet but locally important phrases as well as total energy.
    def tiles(z):
        return np.array(
            [
                v.sum()
                for v in np.array_split(
                    z, max(1, round(len(mix) / (0.32 * rate))), axis=1
                )
            ]
        )

    for guide in guides:
        g = _spec(guide.audio)
        cross = g * x.conj()
        transfer = (neighbor(cross.real) + 1j * neighbor(cross.imag)) / power
        energy = abs(g) ** 2
        narrow = "voxlock:blind_peel" in guide.origins
        threshold = 0.34 if narrow else 0.58

        signal = tiles(energy)
        if signal.sum() < 1e-12:
            return False
        for spec in observed:
            error = tiles(abs(g - transfer * spec) ** 2)
            if error.sum() > threshold**2 * signal.sum() or np.any(
                error
                > (threshold + 0.16) ** 2 * np.maximum(signal, 0.03 * signal.max())
            ):
                return False
    return True
