"""Keep previously isolated speech when it agrees with the verified vocal-bus images."""

from __future__ import annotations

from dataclasses import replace
from math import ceil

import numpy as np

from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .shift_consensus import disputed_tiles
from .sung_evidence import correlation
from .types import _SpeechCandidate


def retained_guides(
    old: list[_SpeechCandidate], parts: list[_SpeechCandidate], rate: int
) -> tuple[list[_SpeechCandidate], bool]:
    saved = list(parts)
    taken = set()
    for guide in old:
        affinity = [correlation(guide.audio, c.audio) for c in parts]
        k = int(np.argmax(affinity))
        c = parts[k]
        if (
            k in taken
            or guide.identity_ambiguous
            or c.speaker_id != guide.speaker_id
            or affinity[k] < 0.96
            or max(abs(a) for i, a in enumerate(affinity) if i != k) > 0.15
            or np.linalg.norm(c.audio - guide.audio) > 0.24 * np.linalg.norm(c.audio)
            or np.any(disputed_tiles(guide.audio[None, :], c.audio[None, :], rate))
        ):
            continue
        saved[k] = replace(
            guide,
            origins=tuple(
                dict.fromkeys((*guide.origins, *c.origins, "retained_consensus_guide"))
            ),
        )
        taken.add(k)
    return saved, bool(taken)


def verify_retained(
    engine: _DecomposerContext,
    mix: np.ndarray,
    dry: np.ndarray,
    parts: list[_SpeechCandidate],
) -> bool:
    # The hybrid is what will actually be written. Check its activity with
    # the bed present and absent, not just the proposal it was derived from.
    rate = engine.sample_rate
    width = min(len(mix), 8 * rate)
    for lo in np.linspace(
        0, len(mix) - width, 1 + ceil((len(mix) - width) / (6 * rate))
    ).astype(int):
        sl = slice(lo, lo + width)
        local = [replace(c, audio=c.audio[sl]) for c in parts if np.any(c.audio[sl])]
        if len(local) < 2:
            continue
        if len(local) > 3:
            return False
        signals = [c.audio for c in local]
        if not all(
            confirms_activity(engine, z[sl], signals, local) for z in (mix, dry)
        ):
            return False
    return True
