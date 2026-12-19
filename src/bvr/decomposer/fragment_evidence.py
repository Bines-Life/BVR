"""Local waveform and identity evidence for joining previously separate tracks."""

from __future__ import annotations

from itertools import permutations
from math import ceil

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext


def _tiles(audio: np.ndarray, width: int) -> np.ndarray:
    return np.pad(audio, (0, -len(audio) % width)).reshape(-1, width)


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(1) / np.maximum(
        1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )


def complementary(group: list[np.ndarray], source: np.ndarray, rate: int) -> bool:
    """Colored fragments can be complementary even when scalar projections fail."""
    summed = sum(group, start=np.zeros_like(source))
    if np.linalg.norm(summed - source) > 0.20 * np.linalg.norm(source):
        return False
    width = round(0.24 * rate)
    total, target = _tiles(summed, width), _tiles(source, width)
    # A good sum alone can hide an additional source carried in opposite
    # phase by two fragments. Reject destructive interference on active tiles.
    powers = np.stack([(_tiles(a, width) ** 2).sum(1) for a in group])
    audible = (
        powers > np.maximum(1e-10, 0.01 * powers.max(axis=1, keepdims=True))
    ).any(axis=0)
    if np.any((total**2).sum(1)[audible] < 0.75 * powers.sum(0)[audible]):
        return False
    norm = np.linalg.norm(total, axis=1)
    active = norm > max(1e-8, 0.10 * norm.max())
    if not active.any() or np.any(_cosines(total, target)[active] < 0.85):
        return False
    for part in group:
        tile = _tiles(part, width)
        norm = np.linalg.norm(tile, axis=1)
        active = norm > max(1e-8, 0.12 * norm.max())
        if not active.any() or np.any(
            _cosines(tile, target - total + tile)[active] < 0.35
        ):
            return False
    return True


def same_talker(
    engine: _DecomposerContext,
    group: list[np.ndarray],
    source: np.ndarray,
    rivals: list[np.ndarray],
    tight_sum: bool,
) -> bool:
    # Compare disjoint excerpts owned by different fragments. A short piece
    # without independent words may supply complementary energy; a lone short
    # word without identity evidence could be a third person and vetoes a join.
    rate = engine.sample_rate
    width = round(0.10 * rate)
    target = _tiles(source, width)
    power = np.stack([(_tiles(a, width) ** 2).sum(1) for a in group])
    total = power.sum(0)
    source_power = (target**2).sum(axis=1)
    vectors = []
    for p in power:
        active = p > max(1e-10, 0.02 * p.max())
        # An old fragment can contain both an identified phrase and a lost
        # word. Excluding the silent target tiles from its identity sample
        # must not silently remove that word from the exported project.
        if np.any(active & (source_power < 0.10 * p)):
            return False
        owned = active & (p > 0.58 * total) & (source_power > width * 1e-5)
        samples = target[owned].ravel()
        if len(samples) < 0.6 * rate:
            if not tight_sum or np.any(active & (p > 0.90 * total)):
                return False
            continue
        vectors.append(engine._embedder.embed(normalize_level(samples), rate))
    if len(vectors) < 2:
        return False
    for a, b in permutations(vectors, 2):
        score, _, margin = engine._target_match(a, b, rivals)
        if not engine._match_passes_consistency(score, margin):
            return False
    return True


def single_voices(engine: _DecomposerContext, signals: list[np.ndarray]) -> bool:
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    n, rate = len(signals[0]), engine.sample_rate
    width = min(8 * rate, n)
    heard = np.zeros(len(signals), dtype=bool)
    # The final window gets full context too. Slot numbers have meaning only
    # inside one window; compare durations, never IDs across windows.
    for start in np.linspace(0, n - width, 1 + ceil((n - width) / (6 * rate))).astype(
        int
    ):
        data = diarizer.local_activity(
            [normalize_level(x[start : start + width]) for x in signals], 0
        )
        if data is None:
            return False
        rows, _, hop = data
        durations = np.sort(rows.sum(axis=1) * hop, axis=1)
        if durations.shape[1] < 2 or np.any(
            durations[:, -2] > np.maximum(0.10, 0.04 * durations[:, -1])
        ):
            return False
        heard |= durations[:, -1] >= 0.6
    return bool(heard.all())
