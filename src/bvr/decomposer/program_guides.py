"""Check that cleaning the dialogue channel preserves previously attributed voices."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .context import _DecomposerContext
from .sung_evidence import correlation, scores
from .types import _SpeechCandidate


def preserves_guides(
    engine: _DecomposerContext,
    guides: list[_SpeechCandidate],
    candidates: list[_SpeechCandidate],
    vocals: np.ndarray,
    music: np.ndarray,
) -> bool:
    rate = engine.sample_rate
    for guide in guides:
        for start, end, _ in guide.clips:
            cuts = (
                np.linspace(
                    round(start * rate),
                    min(len(vocals), round(end * rate)),
                    max(1, round((end - start) / 2)) + 1,
                )
                .round()
                .astype(int)
            )
            for lo, hi in pairwise(cuts):
                if hi - lo < 0.20 * rate:
                    continue
                sl = slice(lo, hi)
                old = guide.audio[sl]
                energy = float(old @ old)
                if energy <= 1e-9:
                    continue
                basis = np.column_stack(
                    [*(c.audio[sl] for c in candidates), vocals[sl], music[sl]]
                )
                coeff = np.linalg.lstsq(basis, old, rcond=None)[0]
                error = old - basis @ coeff
                if error @ error > 0.42 * energy:
                    return False
                # Explicit dialogue on a guide cannot be explained by sending it
                # to the music bus. It must also be present on a new speech stem.
                if max(correlation(c.audio[sl], old) for c in candidates) < 0.42:
                    s = scores(engine, old)
                    if s["speech"] >= 0.72 and s["singing"] < 0.25:
                        return False
    return True


def all_guides_retained(
    guides: list[_SpeechCandidate],
    candidates: list[_SpeechCandidate],
    vocals: np.ndarray,
    rate: int,
) -> bool:
    if not guides or len(guides) != len(candidates):
        return False
    claimed = set()
    for g in guides:
        affinity = np.array([correlation(g.audio, c.audio) for c in candidates])
        j = int(np.argmax(affinity))
        if (
            j in claimed
            or affinity[j] < 0.65
            or (len(affinity) > 1 and np.sort(affinity)[-2] > affinity[j] - 0.18)
        ):
            return False
        claimed.add(j)
        for a, b, _ in g.clips:
            cuts = (
                np.linspace(
                    round(a * rate), round(b * rate), max(1, round((b - a) / 1.5)) + 1
                )
                .round()
                .astype(int)
            )
            for lo, hi in pairwise(cuts):
                old = g.audio[lo:hi]
                new = candidates[j].audio[lo:hi]
                if len(old) < 0.18 * rate or np.linalg.norm(old) < 1e-6:
                    continue
                if (
                    correlation(old, new) < 0.45
                    or abs(correlation(old, vocals[lo:hi])) > 0.38
                ):
                    return False
    return True
