"""Check stable separated waveforms against independent frame-level overlap decisions."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .activity_edges import propose_edges
from .activity_identity import holds_identity, retained_voice_with_interjection
from .context import _DecomposerContext
from .residual_witness import explains_mixture
from .role_context import contextual_speech, speech_role
from .shift_consensus import stable_observations
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _simultaneous
from .types import _SpeechCandidate

ORIGIN = "sepformer:activity_checked"


def _supports_sources(labels: np.ndarray, hop: float, count: int) -> bool:
    # Slot numbers are local to each input. Compare times, not slot indices
    # across inputs. Within one output a second recurring slot is a veto, even
    # when the two voices alternate and never overlap on that track.
    if labels.shape[2] < 2:
        return False
    original = labels[0].sum(axis=1) >= 2
    singles = []
    for row in labels[1 : count + 1]:
        duration = np.sort(row.sum(axis=0) * hop)
        if duration[-1] < 0.6 or duration[-2] > max(0.10, 0.04 * duration[-1]):
            return False
        singles.append(row.sum(axis=1) == 1)
    for k, (i, j) in enumerate(combinations(range(count), 2)):
        # The powerset model supports two concurrent local slots. With three
        # candidates, listen to every pair both with and without the third.
        pair = original if count == 2 else labels[1 + count + k].sum(axis=1) >= 2
        together = singles[i] & singles[j]
        evidence = pair & together & original
        if evidence.sum() * hop < 0.32 or evidence.sum() < 0.70 * together.sum():
            return False
    return True


def activity_window(
    engine: _DecomposerContext,
    x: np.ndarray,
    views: list[np.ndarray],
    minimum: int,
    guides: list[_SpeechCandidate] | None = None,
    *,
    contextual: bool = False,
) -> list[_SpeechCandidate] | None:
    # This verifier can run after another route has already found a usable
    # result. A local inference failure must not discard those earlier stems.
    try:
        return _supported_candidates(engine, x, views, minimum, guides, contextual)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None


def _supported_candidates(
    engine: _DecomposerContext,
    x: np.ndarray,
    views: list[np.ndarray],
    minimum: int,
    guides: list[_SpeechCandidate] | None,
    contextual: bool,
) -> list[_SpeechCandidate] | None:
    diarizer = getattr(engine, "_diarizer", None)
    rate = engine.sample_rate
    if diarizer is None or not views or len(x) < 2 * rate:
        return None
    for count in range(min(3, engine.config.max_speakers), max(2, minimum) - 1, -1):
        options = stable_observations(views, x, count, rate)
        for observations in options:
            images = np.mean(observations, axis=0)
            sources = project_speech(x, list(images), rate)
            pairs = list(combinations(range(count), 2))
            if not all(_simultaneous(sources[i], sources[j], rate) for i, j in pairs):
                continue
            candidates = []
            for source in sources:
                c = engine._analyze_candidate(source, ORIGIN)
                if c is None or not speech_role(engine, source, contextual=contextual):
                    break
                candidates.append(
                    _restore_turn_edges(c, source, rate, engine.config.fade_ms)
                )
            if len(candidates) != count:
                continue
            if confirms_activity(engine, x, sources, candidates, guides):
                engine._assign_known_identities(candidates)
                known = [c.speaker_id for c in candidates if c.speaker_id]
                if len(known) != len(set(known)):
                    continue
                result = checked_edges(
                    engine,
                    x,
                    sources,
                    candidates,
                    observations,
                    guides,
                    contextual=contextual,
                )
                if contextual and not _rendered_group(
                    engine, x, result, candidates, guides
                ):
                    continue
                return result
        if options:
            break
    return None


def _rendered_group(engine, mix, result, original, guides):
    signals = [c.audio for c in result]
    if not explains_mixture(mix, np.stack(signals), engine.sample_rate):
        return False
    # A successful repair already checked roles and activity on the new WAVs.
    # Without it the earlier votes concern the raw estimates, before VAD crops.
    return result is not original or (
        all(contextual_speech(engine, s) for s in signals)
        and confirms_activity(engine, mix, signals, result, guides)
    )


def checked_edges(
    engine, x, sources, candidates, observations, guides=None, *, contextual=False
):
    # An optional failed measurement must not discard the already verified group.
    try:
        repaired = propose_edges(
            engine, x, sources, candidates, observations, contextual=contextual
        )
        if repaired and confirms_activity(
            engine, x, [c.audio for c in repaired], repaired, guides
        ):
            return repaired
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        pass
    return candidates


def confirms_activity(engine, x, sources, candidates, guides=None) -> bool:
    """Verify each output alone and in every pair, including after a context shift."""
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    count = len(candidates)
    signals = [x, *sources]
    if count > 2:
        signals.extend(a + b for a, b in combinations(sources, 2))
    signals = [normalize_level(a) for a in signals]
    for offset in (0, round(0.8 * engine.sample_rate)):
        data = diarizer.local_activity(signals, offset)
        if data is None:
            return False
        labels, centers, hop = data
        if not _supports_sources(labels, hop, count):
            return False
        if (
            offset == 0
            and not holds_identity(
                engine, candidates, labels[1 : 1 + count], centers, hop
            )
            and not retained_voice_with_interjection(
                engine, x, guides, candidates, labels, centers, hop
            )
        ):
            return False
    return True
