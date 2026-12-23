"""Attribute a proposed film-score vocal to the buses that actually carry it."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .sung_evidence import correlation, scores


def projected_part(bus, singer, alternate, dialogue):
    def spec(x):
        return stft(x, nperseg=512, noverlap=384)[2]

    def smooth(x):
        return uniform_filter(x, (5, 9), mode="nearest")

    def power(x):
        return np.maximum(1e-14, smooth(abs(x) ** 2))

    def cross(x, y):
        return smooth((x * y.conj()).real)

    s, v, d, b = map(spec, (singer, alternate, dialogue, bus))
    gain = np.clip(cross(b, s) / power(s), 0, 1)
    agreement = np.clip(cross(s, v) / np.sqrt(power(s) * power(v)), 0, 1)
    protection = power(s) / (power(s) + 0.2 * power(d))
    return istft(s * gain * np.sqrt(agreement * protection), nperseg=512, noverlap=384)[
        1
    ][: len(bus)].astype(np.float32)


def sings(engine, x):
    if np.mean(x * x) < 1e-10:
        return False
    p = scores(engine, x)
    return p["singing"] >= max(0.35, p["speech"] + 0.12)


def checked_part(bus, singer, alternate, dialogue):
    if correlation(bus, singer) < 0.12:
        return None
    move = projected_part(bus, singer, alternate, dialogue)
    if (
        min(correlation(move, singer), correlation(move, alternate)) < 0.45
        or abs(correlation(move, dialogue)) > 0.14
    ):
        return None
    # On both halves, the move must explain real bus energy. A mask estimated on
    # the music cannot put a singer on a silent or unrelated speaker track.
    for b, y in zip(np.array_split(bus, 2), np.array_split(move, 2), strict=True):
        if 2 * (b @ y) <= y @ y or np.linalg.norm(y) < 0.035 * np.linalg.norm(b):
            return None
    return move
