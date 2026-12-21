"""Check source continuity on held-out speech with BVR's existing extraction matcher."""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .sung_evidence import correlation
from .types import _SpeechCandidate


def _positions(length: int, centers: np.ndarray, width: int) -> np.ndarray:
    if not len(centers):
        return np.empty(0, dtype=np.intp)
    indices = centers[:, None] + np.arange(width) - width // 2
    return indices[(indices >= 0) & (indices < length)]


def holds_identity(
    engine: _DecomposerContext,
    candidates: list[_SpeechCandidate],
    rows: np.ndarray,
    centers: np.ndarray,
    hop: float,
) -> bool:
    # Reuse BVR's extraction consistency test, twice. Each enrollment contains
    # only frames the independent detector attributed to a single voice; test
    # on the other half and compare with the same half of every other person.
    halves = []
    width = round(hop * engine.sample_rate)
    for c, row in zip(candidates, rows, strict=True):
        selected = (row.sum(axis=1) == 1) & row[
            :, int(np.argmax(row.sum(axis=0)))
        ].astype(bool)
        active = c.audio[_positions(len(c.audio), centers[selected], width)]
        if len(active) < 1.2 * engine.sample_rate:
            return False
        halves.append(
            [
                engine._embedder.embed(normalize_level(a), engine.sample_rate)
                for a in np.array_split(active, 2)
            ]
        )
    for i, (early, late) in enumerate(halves):
        for own, other, epoch in ((early, late, 1), (late, early, 0)):
            rivals = [pair[epoch] for j, pair in enumerate(halves) if j != i]
            score, _, margin = engine._target_match(own, other, rivals)
            if not engine._match_passes_consistency(score, margin):
                return False
    return True


def retained_voice_with_interjection(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate] | None,
    candidates: list[_SpeechCandidate],
    labels: np.ndarray,
    centers: np.ndarray,
    hop: float,
) -> bool:
    """Check a short interruption against a separately extracted, continuing speaker.

    Use the exact same overlapping instants for both sides of the comparison.
    A long uninterrupted phrase cannot provide evidence for the shorter voice.
    """
    if not guides or len(guides) != 1 or len(candidates) != 2:
        return False
    guide = guides[0].audio
    aff = [correlation(guide, c.audio) for c in candidates]
    j = int(np.argmax(aff))
    if aff[j] < 0.955 or abs(aff[1 - j]) > 0.13:
        return False
    original, stay, join = [
        row.sum(axis=1) for row in (labels[0], labels[j + 1], labels[2 - j])
    ]
    width = round(hop * engine.sample_rate)
    solo = _positions(
        len(x), centers[(original == 1) & (stay == 1) & (join == 0)], width
    )
    both = _positions(
        len(x), centers[(original == 2) & (stay == 1) & (join == 1)], width
    )
    primary, child = candidates[j].audio, candidates[1 - j].audio
    if (
        len(solo) < engine.sample_rate
        or len(both) < 1.2 * engine.sample_rate
        or correlation(primary[solo], x[solo]) < 0.95
    ):
        return False
    vectors = []
    for pos in np.array_split(both, 2):
        # A scalar projection onto the old guide must account for at least
        # 80% of its energy on the retained voice, and at most 4% on the child.
        main = correlation(guide[pos], primary[pos])
        rival = correlation(guide[pos], child[pos])
        if main <= 0 or main**2 < 0.80 or rival**2 > 0.04:
            return False
        vectors.append(
            [
                engine._embedder.embed(normalize_level(z[pos]), engine.sample_rate)
                for z in (primary, child)
            ]
        )
    for a, b in (vectors, vectors[::-1]):
        score, _, margin = engine._target_match(a[1], b[1], [b[0]])
        if (
            score < engine._engine_config.match_threshold
            or not engine._match_passes_consistency(score, margin)
        ):
            return False
    return True
