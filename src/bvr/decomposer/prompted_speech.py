"""Check short blind estimates by asking a second model to keep each voice in turn."""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .shift_consensus import separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import correlation
from .types import _SpeechCandidate

ORIGIN = "sepformer:target_checked"


def _voice_response(engine, x, part, test, sources, j, anchored):
    r = engine.sample_rate
    if len(part) < 0.60 * r or engine._extractor is None:
        return False
    # VoxLock ignores references under three seconds, auto-enrolling from the
    # mixture instead. Repeat only the enrollment half to satisfy its interface;
    # score the *other* half, which has not occurred in that prompt.
    unit = np.pad(part, (0, round(0.09 * r)))
    cue = np.tile(unit, max(1, int(np.ceil(3.2 * r / len(unit)))))
    probe = engine._extractor.extract(
        np.pad(x, (0, max(0, 4 * r - len(x)))), reference=normalize_level(cue)
    )[: len(x)]
    whole = [correlation(probe, s) for s in sources]
    local = [correlation(probe[test], s[test]) for s in sources]

    def rival(scores):
        return max(s for k, s in enumerate(scores) if k != j)

    if whole[j] < 0.78 or whole[j] - rival(whole) < 0.30:
        return False
    if local[j] >= 0.78 and local[j] - rival(local) >= 0.18:
        return True
    return anchored and local[j] >= 0.50 and local[j] >= rival(local)


def matches_held_out(engine, x, sources, c, j, anchored):
    rate = engine.sample_rate
    positions = np.concatenate(
        [np.arange(round(lo * rate), round(hi * rate)) for lo, hi, _ in c.clips]
    )
    one, two = np.array_split(positions, 2)
    return all(
        _voice_response(engine, x, sources[j][enroll], test, sources, j, anchored)
        for enroll, test in ((one, two), (two, one))
    )


def prompted_dialogue(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate],
    *,
    views: list[np.ndarray] | None = None,
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    if (
        engine._extractor is None
        or not engine.config.enable_target_extraction
        or not 2 * rate <= len(x) <= 10 * rate
    ):
        return None
    if views is None:
        views = separation_views(engine, x)
    for count in range(min(3, engine.config.max_speakers), 1, -1):
        options = stable_groups(views, x, count, rate)
        for groups in options:
            sources = project_speech(x, list(groups), rate)
            candidates = []
            for j, z in enumerate(sources):
                c = engine._analyze_candidate(z, ORIGIN)
                if c is None:
                    break
                c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
                anchored = any(
                    correlation(g.audio, z) > 0.93
                    and all(
                        abs(correlation(g.audio, b)) < 0.16
                        for k, b in enumerate(sources)
                        if k != j
                    )
                    for g in guides
                )
                if not matches_held_out(engine, x, sources, c, j, anchored):
                    break
                candidates.append(c)
            if len(candidates) == count:
                engine._assign_known_identities(candidates)
                ids = [c.speaker_id for c in candidates if c.speaker_id]
                if len(ids) == len(set(ids)):
                    return candidates
        # Don't count an unexplained stable third stream as part of either of
        # two people just because the two-way test has fewer conditions.
        if options:
            break
    return None
