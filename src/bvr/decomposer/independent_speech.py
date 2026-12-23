"""Certify actual speech in repeatable source images without trusting prior track IDs."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .activity_evidence import activity_window, checked_edges
from .context import _DecomposerContext
from .shift_consensus import one_dominant_stream, separation_views, stable_observations
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _distinct_voices, _speech_excerpts
from .types import _SpeechCandidate

ORIGIN = "sepformer:independent_dialogue"


def independent_window(
    engine: _DecomposerContext,
    x: np.ndarray,
    *,
    views: list[np.ndarray] | None = None,
    check_activity: bool = True,
) -> list[_SpeechCandidate] | None:
    if views is None:
        views = separation_views(engine, x)
    if not views:
        return None
    match = engine._engine_config.match_threshold
    margin = engine.config.extraction_consistency_margin
    for count in range(min(3, engine.config.max_speakers), 0, -1):
        if count == 1:
            options = [[x[None, :]]] if one_dominant_stream(views, x) else []
        else:
            options = stable_observations(views, x, count, engine.sample_rate)
        for observations in options:
            signals = observations[0] if count == 1 else np.mean(observations, axis=0)
            candidates = []
            anchors = []
            sources = project_speech(x, list(signals), engine.sample_rate)
            for z in sources:
                c = engine._analyze_candidate(z, ORIGIN)
                if c is None:
                    break
                c = _restore_turn_edges(c, z, engine.sample_rate, engine.config.fade_ms)
                v = _speech_excerpts(engine, c)
                if v is None:
                    break
                rest = v.sum(axis=0) - v
                if np.any(
                    np.sum(v * rest, axis=1) < match * np.linalg.norm(rest, axis=1)
                ):
                    break
                candidates.append(c)
                anchors.append(v)
            if len(candidates) != count or any(
                not _distinct_voices(a, b, match, margin)
                for a, b in combinations(anchors, 2)
            ):
                continue
            engine._assign_known_identities(candidates)
            known = [c.speaker_id for c in candidates if c.speaker_id]
            if len(known) != len(set(known)):
                continue
            if check_activity and count < 3:
                extra = activity_window(engine, x, views, count + 1)
                if extra is not None:
                    return extra
            return checked_edges(engine, x, sources, candidates, observations)
    return activity_window(engine, x, views, 2) if check_activity else None
