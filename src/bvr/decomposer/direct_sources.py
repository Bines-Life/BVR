"""Reuse a single set of shifted separator runs for the independent speech checks."""

from __future__ import annotations

import numpy as np

from .activity_evidence import activity_window
from .anchor_residual import anchored_three
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .independent_speech import independent_window
from .program_windows import independent_dialogue
from .prompted_speech import prompted_dialogue
from .shift_consensus import separation_views
from .types import _SpeechCandidate


def direct_sources(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate],
    minimum: int,
):
    views = None
    if len(x) <= _WINDOWED_SEPARATION_WINDOW_SECONDS * engine.sample_rate:
        views = separation_views(engine, x)
        stems = independent_window(engine, x, views=views, check_activity=False)
        if stems is None or len(stems) < 3:
            triple = anchored_three(engine, x, guides, views)
            if triple:
                return triple, views
    else:
        stems = independent_dialogue(engine, x, minimum=minimum)
    if stems is None or len(stems) < minimum:
        stems = prompted_dialogue(engine, x, guides, views=views)
    if views is not None:
        extra = activity_window(
            engine, x, views, max(minimum, len(stems or []) + 1), guides
        )
        if extra is not None:
            stems = extra
    return (stems if stems is not None and len(stems) >= minimum else None), views
