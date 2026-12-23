"""Retry unresolved dialogue using clip tags for roles and frame labels for overlap."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .activity_evidence import activity_window
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .program_windows import checked_windows
from .role_context import ORIGIN
from .shift_consensus import separation_views
from .sung_evidence import scores
from .types import _SpeechCandidate


def contextual_dialogue(
    engine: _DecomposerContext,
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    views: list[np.ndarray] | None,
) -> list[_SpeechCandidate] | None:
    diarizer = engine._diarizer
    if diarizer is None or engine._semantic is None:
        return None

    def check(lo, hi):
        x = mix[lo:hi]
        r = engine.sample_rate
        if len(x) < 2 * r:
            return None
        s = scores(engine, x)
        if s["speech"] < 0.75 or s["singing"] >= 0.20:
            return None
        data = diarizer.local_activity([normalize_level(x)], 0)
        if data is None:
            return None
        labels, _, hop = data
        if (labels[0].sum(axis=1) >= 2).sum() * hop < 0.32:
            return None
        whole = lo == 0 and hi == len(mix)
        observations = (
            views if whole and views is not None else separation_views(engine, x)
        )
        return activity_window(
            engine,
            x,
            observations,
            max(2, len(guides)) if whole else 2,
            guides if whole else None,
            contextual=True,
        )

    result = (
        check(0, len(mix))
        if len(mix) <= engine.sample_rate * _WINDOWED_SEPARATION_WINDOW_SECONDS
        else checked_windows(engine, mix, check)
    )
    return (
        [replace(c, origins=(*c.origins, ORIGIN)) for c in result] if result else None
    )
