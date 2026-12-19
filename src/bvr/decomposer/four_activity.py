"""Require overlapping, distinct speech on the exported images and their pairs."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from .activity_identity import holds_identity
from .context import _DecomposerContext
from .types import _SpeechCandidate


def explains(audio: np.ndarray, signals: np.ndarray, rate: int) -> bool:
    count = max(1, round(len(audio) / (0.32 * rate)))

    # Equal-sized tiles keep the final synthesis fade within a normal-sized
    # observation, even if the file ends just after a tile boundary.
    def energy(x: np.ndarray) -> np.ndarray:
        return np.asarray([v @ v for v in np.array_split(x, count)])

    power = energy(audio)
    remainder = energy(audio - signals.sum(0))
    return bool(
        remainder.sum() < 0.02 * power.sum()
        and np.all(remainder < 0.09 * np.maximum(power, 0.01 * power.max()))
    )


def _pairs_supported(
    y: np.ndarray, labels: np.ndarray, centers: np.ndarray, hop: float, rate: int
) -> bool:
    count = len(y)
    pairs = list(combinations(range(count), 2))
    if (
        labels.ndim != 3
        or labels.shape[:2] != (1 + count + len(pairs), len(centers))
        or not len(centers)
        or labels.shape[2] < 2
    ):
        return False
    singles = labels[1 : 1 + count]
    durations = np.sort(singles.sum(axis=1) * hop, axis=1)
    if np.any(durations[:, -1] < 0.6) or np.any(durations[:, -2] > 0.10):
        return False
    # VAD hangs over between syllables. Check simultaneous speech where
    # both exported speakers have audible energy, in every pair.
    positions = np.clip(
        centers[:, None] + np.arange(-rate // 40, rate // 40 + 1, 4),
        0,
        y.shape[1] - 1,
    )
    power = np.mean(y[:, positions] ** 2, axis=-1)
    audible = (power > 0.01 * power.max(axis=1, keepdims=True)) & (singles.sum(-1) == 1)
    for k, (i, j) in enumerate(pairs):
        both = audible[i] & audible[j]
        evidence = (
            both & (labels[0].sum(-1) >= 2) & (labels[1 + count + k].sum(-1) >= 2)
        )
        if evidence.sum() * hop < 0.32 or evidence.sum() < 0.70 * both.sum():
            return False
    return True


def supports_activity(
    engine: _DecomposerContext,
    mix: np.ndarray,
    candidates: list[_SpeechCandidate],
    *,
    check_embedding: bool = True,
) -> bool:
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    y = np.stack([c.audio for c in candidates])
    pairs = combinations(range(len(y)), 2)
    clips = [normalize_level(v) for v in (mix, *y, *(y[i] + y[j] for i, j in pairs))]
    rate = engine.sample_rate
    for offset in (0, round(0.8 * rate)):
        data = diarizer.local_activity(clips, offset)
        if data is None:
            return False
        labels, centers, hop = data
        if not _pairs_supported(y, labels, centers, hop, rate):
            return False
        if (
            check_embedding
            and offset == 0
            and not holds_identity(
                engine, candidates, labels[1 : 1 + len(y)], centers, hop
            )
        ):
            return False
    return True
