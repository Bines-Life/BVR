"""Keep only upper-band speech supported in the full mix and with each rival removed."""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..separation.wideband import WidebandSeparator


def _spec(x):
    return stft(x, nperseg=512, noverlap=384)[2]


def _wave(x, n):
    return istft(x, nperseg=512, noverlap=384)[1][..., :n].astype(np.float32)


def _smooth(x):
    return uniform_filter(x, size=(1,) * (x.ndim - 2) + (3, 5))


def _order(anchors, outputs, whole):
    norms = np.outer(np.linalg.norm(anchors, axis=1), np.linalg.norm(outputs, axis=1))
    corr = (anchors @ outputs.T) / np.maximum(1e-12, norms)
    order = max(
        permutations(range(len(outputs)), len(anchors)),
        key=lambda o: min(corr[i, j] for i, j in enumerate(o)),
    )
    for i, j in enumerate(order):
        rivals = np.abs(np.delete(corr[i], j))
        if corr[i, j] < (0.88 if whole else 0.78) or (
            (whole and rivals.max() > 0.20) or corr[i, j] - rivals.max() < 0.15
        ):
            return None
    return list(order)


def supported_bands(
    mix: np.ndarray, sources: list[np.ndarray], witness: WidebandSeparator, rate: int
) -> np.ndarray | None:
    """Return three source waveforms; leave disputed high-frequency energy in the residual."""
    n = len(mix)
    mix_spec, base = _spec(mix), _spec(np.stack(sources))
    # Fade at the top of the 8 kHz separator's measured passband.
    high = np.clip((np.arange(len(mix_spec)) * rate / 512 - 3200) / 600, 0, 1)[:, None]
    low = _wave((1 - high) * base, n)
    power = np.maximum(1e-12, _smooth(np.abs(mix_spec) ** 2))
    contexts = ((0, 1, 2), *combinations(range(3), 2))
    full = full_support = agreed = None
    for ids in contexts:
        remaining = list(ids)
        excluded = [i for i in range(3) if i not in ids]
        # Keep every high-frequency sample in place. Removing a whole stem
        # would also remove the very interference whose ownership is in doubt.
        audio = mix - low[excluded[0]] if excluded else mix
        raw = witness.separate(audio)
        if raw is None:
            return None
        order = _order(low[remaining], _wave((1 - high) * _spec(raw), n), not excluded)
        if order is None:
            return None
        spectrum = _spec(raw[order])
        support = np.clip(_smooth(np.real(spectrum * np.conj(mix_spec))) / power, 0, 1)
        if not excluded:
            full, full_support, agreed = spectrum, support, support.copy()
        else:
            assert agreed is not None
            agreed[remaining] = np.minimum(agreed[remaining], support)
    assert full is not None and full_support is not None and agreed is not None
    # Normalizing across speakers would force an unexplained fourth sound
    # back into one of them. Only attenuate the independently measured image.
    keep = agreed / np.maximum(1e-7, full_support)
    return _wave((1 - high) * base + high * full * keep, n)
