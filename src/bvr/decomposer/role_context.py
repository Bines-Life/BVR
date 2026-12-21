"""Check speech on overlapping regions with enough context for the AudioSet tagger."""

from __future__ import annotations

import numpy as np

from .context import _DecomposerContext
from .sung_evidence import consistent_role, scores

ORIGIN = "audioset:context_checked_dialogue"


def contextual_speech(engine: _DecomposerContext, audio: np.ndarray) -> bool:
    rate, n = engine.sample_rate, len(audio)
    if n < 2 * rate:
        return False
    width = min(n, max(2 * rate, min(3 * rate, round(0.75 * n))))
    starts = (
        np.linspace(0, n - width, 1 + int(np.ceil((n - width) / (width / 2))))
        .round()
        .astype(int)
    )
    # Keep the recorded times (including pauses). With additional context on
    # either side, speech must still win on every part, not just on average.
    for a, b in dict.fromkeys([(0, n), *((int(i), int(i) + width) for i in starts)]):
        s = scores(engine, audio[a:b])
        if (
            s["speech"] < 0.78
            or s["singing"] >= 0.18
            or max(s["music"], s["animal"], s["environment"]) > s["speech"] - 0.30
        ):
            return False
    # Don't hide a shorter switch to singing inside longer speech contexts.
    for chunk in np.array_split(audio, max(2, round(n / (2 * rate)))):
        s = scores(engine, chunk)
        if s["singing"] >= 0.35 and s["singing"] >= s["speech"] - 0.10:
            return False
    return True


def speech_role(
    engine: _DecomposerContext, audio: np.ndarray, *, contextual: bool
) -> bool:
    if contextual:
        return contextual_speech(engine, audio)
    return consistent_role(engine, audio, "speech")
