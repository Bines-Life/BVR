"""Recover unresolved short mono dialogue after the existing separation routes decline."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .context import _DecomposerContext
from .four_activity import explains, supports_activity
from .recursive_four import affinity, recursive_images
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

ORIGIN = "mono:verified_four_speakers"


def recover_four(
    engine: _DecomposerContext, mix: np.ndarray, old: list[_SpeechCandidate]
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    rate, wide = engine.sample_rate, getattr(engine, "_wideband", None)
    if (
        rate != 16000
        or not 2 * rate <= len(mix) <= 8 * rate
        or len(old) not in (3, 4)
        or engine.config.max_speakers < 4
        or wide is None
        or not wide.available
        or engine._blind_separator is None
        or engine._diarizer is None
        or any(c.identity_ambiguous or c.speaker_id for c in old)
        or not consistent_role(engine, mix, "speech")
    ):
        return None
    guides = np.stack([c.audio for c in old])
    signals = recursive_images(mix, guides, wide, engine._blind_separator, rate)
    if signals is None or not explains(mix, signals, rate):
        return None
    corr = affinity(guides, signals)
    i, order = linear_sum_assignment(-corr)
    if len(old) == 4 and np.min(corr[i, order]) >= 0.90:
        return None  # The proposed voices are already represented individually.
    result = []
    for j in [*order, *(k for k in range(4) if k not in order)]:
        y = signals[j]
        c = engine._analyze_candidate(y, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, y, rate, engine.config.fade_ms)
        if not consistent_role(engine, c.audio, "speech"):
            return None
        result.append(c)
    actual = np.stack([c.audio for c in result])
    if not explains(mix, actual, rate) or not supports_activity(engine, mix, result):
        return None
    engine._assign_known_identities(result)
    known = [c.speaker_id for c in result if c.speaker_id]
    if any(c.identity_ambiguous for c in result) or len(set(known)) != len(known):
        return None
    return result, mix - actual.sum(0)
