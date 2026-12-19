"""Distribute the remaining dialogue spectrum across supported speech images."""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft


def project_speech(
    dialogue: np.ndarray, groups: list[np.ndarray], rate: int
) -> list[np.ndarray]:
    if len(groups) == 1:
        return [dialogue]

    def spec(a):
        return stft(a, nperseg=512, noverlap=384)[2]

    g = np.stack([spec(x) for x in groups])
    p = np.abs(g) ** 2
    cut = round(3700 * 512 / rate)
    p[:, cut:] = p[:, round(2100 * 512 / rate) : cut].mean(axis=1, keepdims=True)
    p += 1e-16
    z = g + p / p.sum(axis=0) * (spec(dialogue) - g.sum(axis=0))
    return [
        istft(x, nperseg=512, noverlap=384)[1][: len(dialogue)].astype("float32")
        for x in z
    ]
