"""Check whether a crowded residual becomes monophonic when a claimed participant is removed."""

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from .activity_identity import holds_identity
from .context import _DecomposerContext
from .types import _SpeechCandidate


def observed_overlaps(engine: _DecomposerContext, x: np.ndarray) -> bool:
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    for offset in (0, round(0.8 * engine.sample_rate)):
        rows = diarizer.local_activity([normalize_level(x)], offset)
        if rows is None:
            return False
        labels, _, hop = rows
        if (labels[0].sum(-1) >= 2).sum() * hop < 0.5:
            return False
    return True


def activity_support(
    engine: _DecomposerContext, x: np.ndarray, tracks: list[_SpeechCandidate]
) -> bool:
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    z = np.stack([c.audio for c in tracks])
    n = len(z)
    rate = engine.sample_rate
    rem = x - z.sum(0)
    pairs = list(combinations(range(n), 2))
    clips = [
        normalize_level(a)
        for a in (x, *z, *(a + rem for a in z), *(z[i] + z[j] + rem for i, j in pairs))
    ]
    for offset in (0, round(0.8 * rate)):
        rows = diarizer.local_activity(clips, offset)
        if rows is None:
            return False
        labels, centers, hop = rows
        active = labels.sum(-1)
        singles = active[1 : 1 + n]
        complements = active[1 + n : 1 + 2 * n]
        pos = np.clip(
            centers[:, None] + np.arange(-rate // 40, rate // 40, 4), 0, len(x) - 1
        )
        power = np.mean(z[:, pos] ** 2, axis=-1)
        aud = power > 0.01 * power.max(1, keepdims=True)
        # Segmentation slot numbers can change across silence. This check is
        # for *simultaneous* voices on a claimed isolated signal. Continuity is
        # checked independently using actual audio from the two halves.
        if np.any(((singles >= 2) & aud).sum(1) * hop > 0.10) or np.any(
            ((complements >= 2) & aud).sum(1) * hop > 0.10
        ):
            return False
        for k, (i, j) in enumerate(pairs):
            both = (
                aud[i]
                & aud[j]
                & (singles[i] == 1)
                & (singles[j] == 1)
                & (complements[i] == 1)
                & (complements[j] == 1)
            )
            # Both speakers must be detected together in the original AND in
            # the actual residual with all other voices removed. Muting either
            # of them must undo that observation at the same instants.
            on = both & (active[0] >= 2) & (active[1 + 2 * n + k] >= 2)
            if on.sum() * hop < 0.45 or on.sum() < 0.45 * both.sum():
                return False
        if offset == 0 and not holds_identity(
            engine, tracks, labels[1 : 1 + n], centers, hop
        ):
            return False
    return True
