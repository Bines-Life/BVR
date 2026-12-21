"""Attempt one verified subtraction; never count a separator's fixed slots as people."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..errors import BvrError
from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .independent_speech import independent_window
from .prompted_speech import prompted_dialogue
from .residual_witness import anchor_strength, corroborated
from .shift_consensus import separation_views
from .speech_projection import project_speech
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate

ORIGIN = "sepformer:verified_residual_triple"


def residual_triple(
    engine: _DecomposerContext,
    x: np.ndarray,
    raw: list[np.ndarray],
    guides: list[_SpeechCandidate],
    initial: list[_SpeechCandidate] | None,
):
    rate = engine.sample_rate
    if (
        len(raw) < 3
        or engine.config.max_speakers < 3
        or engine.config.num_speakers != -1
        or engine._diarizer is None
        or len(guides) > 2
        or len(initial or []) >= 3
        or not 2 * rate <= len(x) <= 8 * rate
    ):
        return None
    try:
        # No source in a three-way observation may be just numerical residue.
        if any(
            np.min(np.linalg.norm(v, axis=1)) <= 0.10 * np.linalg.norm(x) for v in raw
        ):
            return None
        views = [np.stack(project_speech(x, list(v), rate)) for v in raw]
        # Prefer already exported guides if they explain a unique stream in
        # every original observation. A verified preliminary speaker is also a
        # possible anchor when the old tracks were mixtures. Avoid retrying it twice.
        seen: list[np.ndarray] = []
        for pool in (guides, initial or []):
            for score, g in sorted(
                ((anchor_strength(c.audio, views), c) for c in pool),
                key=lambda z: -z[0],
            ):
                if (
                    score <= 0
                    or not g.clips
                    or g.identity_ambiguous
                    or any(correlation(g.audio, a) > 0.97 for a in seen)
                ):
                    continue
                seen.append(g.audio)
                rem = x - g.audio
                rv = separation_views(engine, rem)
                parts = independent_window(engine, rem, views=rv)
                if parts is None or len(parts) < 2:
                    parts = prompted_dialogue(engine, rem, [], views=rv)
                if not parts or len(parts) != 2:
                    continue
                candidates = [g, *parts]
                signals = [c.audio for c in candidates]
                ids = [c.speaker_id for c in candidates if c.speaker_id]
                if (
                    len(ids) != len(set(ids))
                    or any(c.identity_ambiguous for c in candidates)
                    or not corroborated(x, np.stack(signals), views, rate)
                    or not all(consistent_role(engine, z, "speech") for z in signals)
                    or not confirms_activity(engine, x, signals, candidates)
                ):
                    continue
                return [replace(c, origins=(*c.origins, ORIGIN)) for c in candidates]
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        pass
    return None
