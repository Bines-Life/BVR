"""Detect when a variable-count separator voices one person's waveform twice."""

import numpy as np

from ..audio import normalize_level
from .recursive_four import affinity


def combine_duplicate(engine, dry: np.ndarray, seeds: np.ndarray) -> np.ndarray | None:
    """Only merge positively coherent fragments corroborated as one audible source."""
    if len(seeds) != 5:
        return None
    mat = np.triu(affinity(seeds, seeds), 1)
    a, b = np.unravel_index(mat.argmax(), mat.shape)
    if mat[a, b] < 0.35:
        return None
    pair = seeds[[a, b]]
    if any(
        affinity(half[:1], half[1:])[0, 0] < 0.20
        for half in np.array_split(pair, 2, axis=1)
    ):
        return None
    other = [k for k in range(len(seeds)) if k not in (a, b)]
    query = dry - seeds[other].sum(0)
    for offset in (0, round(0.8 * engine.sample_rate)):
        data = engine._diarizer.local_activity([normalize_level(query)], offset)
        if data is None:
            return None
        labels, _, hop = data
        durations = np.sort(labels[0].sum(0) * hop)
        if len(durations) < 2 or durations[-2] > 0.10 or durations[-1] < 1.2:
            return None
    # Ask another model to recover the claimed pair from the untouched dialogue
    # minus all competitors. A real second voice is a reason to keep both slots.
    answer = engine._pair_separator.separate(query)
    if (
        answer is None
        or answer.shape != (2, len(query))
        or not np.isfinite(answer).all()
    ):
        return None
    match = affinity(query[None], answer)[0]
    j = int(match.argmax())
    if (
        match[j] < 0.96
        or np.linalg.norm(answer[1 - j]) > 0.25 * np.linalg.norm(query)
        or affinity(pair, answer[j : j + 1]).min() < 0.65
    ):
        return None
    reduced = np.delete(seeds, b, axis=0)
    reduced[a] += seeds[b]
    return reduced
