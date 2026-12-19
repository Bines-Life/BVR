"""Verify previously missing voices using independent broad- and narrow-band measurements."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .activity_evidence import confirms_activity
from .band_ownership import supported_bands
from .context import _DecomposerContext
from .residual_witness import explains_mixture
from .role_context import contextual_speech
from .shift_consensus import separation_views, stable_observations
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

ORIGIN = "convtasnet:band_verified"


def verified_render(engine, mix, candidates, guides):
    signals = [c.audio for c in candidates]
    return explains_mixture(
        mix, np.stack(signals), engine.sample_rate
    ) and confirms_activity(engine, mix, signals, candidates, guides)


def wideband_dialogue(
    engine: _DecomposerContext,
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    views: list[np.ndarray] | None,
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    diarizer = engine._diarizer
    if (
        witness is None
        or not witness.available
        or diarizer is None
        or rate != 16000
        or engine.config.max_speakers < 3
        or not 1 <= len(guides) <= 2
        or not 2 * rate <= len(mix) <= 8 * rate
    ):
        return None
    for offset in (0, round(0.8 * rate)):
        data = diarizer.local_activity([normalize_level(mix)], offset)
        if data is None or (data[0][0].sum(axis=1) >= 2).sum() * data[2] < 0.32:
            return None
    if views is None:
        views = separation_views(engine, mix)
    stable = stable_observations(views, mix, 3, rate)
    if not stable:
        return None
    base = project_speech(mix, list(np.mean(stable[0], axis=0)), rate)
    signals = supported_bands(mix, base, witness, rate)
    if signals is None:
        return None
    candidates = []
    for y in signals:
        c = engine._analyze_candidate(y, ACTIVITY_ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, y, rate, engine.config.fade_ms)
        if not (
            consistent_role(engine, c.audio, "speech")
            or contextual_speech(engine, c.audio)
        ):
            return None
        candidates.append(replace(c, origins=(*c.origins, ORIGIN)))
    if not verified_render(engine, mix, candidates, guides):
        return None
    engine._assign_known_identities(candidates)
    known = [c.speaker_id for c in candidates if c.speaker_id]
    if len(set(known)) != len(known) or any(c.identity_ambiguous for c in candidates):
        return None
    return candidates
