"""Test speaker count against held-out waveform extractions on crowded short dialogue."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..separation.wideband import WidebandSeparator
from .config import DecompositionConfig
from .context import _DecomposerContext
from .four_activity import explains, supports_activity
from .pair_audition import pair_auditions
from .peel_coverage import high_peels, retains_guides
from .recursive_four import affinity, recursive_images
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

ORIGIN = "mono:verified_pair_auditions"


def _audition(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    y: np.ndarray,
    pair: WidebandSeparator,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    rate = engine.sample_rate
    result = []
    for v in y:
        c = engine._analyze_candidate(v, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, v, rate, engine.config.fade_ms)
        if not consistent_role(engine, c.audio, "speech"):
            return None
        result.append(c)
    z = np.stack([c.audio for c in result])
    # Every pair has to be simultaneously audible on the exported waveforms.
    # Honor explicitly configured voiceprint criteria in addition to cue tests.
    cfg = engine.config
    custom = (
        cfg.extraction_consistency_threshold
        != DecompositionConfig.extraction_consistency_threshold
        or cfg.extraction_consistency_margin
        != DecompositionConfig.extraction_consistency_margin
    )
    if not explains(x, z, rate) or not supports_activity(
        engine, x, result, check_embedding=custom
    ):
        return None
    heard = pair_auditions(x, z, pair, rate)
    if heard is None:
        return None
    if len(old) > len(result) and not retains_guides(x, old, z, heard, rate):
        return None
    engine._assign_known_identities(result)
    known = [c.speaker_id for c in result if c.speaker_id]
    if any(c.identity_ambiguous for c in result) or len(known) != len(set(known)):
        return None
    # Use the strongest unique guide assignments for naming even when there
    # are more guides than final tracks. No known/gallery identity is removed.
    _, order = linear_sum_assignment(-affinity(np.stack([c.audio for c in old]), z))
    indices = [*order, *(i for i in range(len(z)) if i not in order)]
    return [result[i] for i in indices], x - z.sum(0)


def crowded_dialogue(
    engine: _DecomposerContext, x: np.ndarray, old: list[_SpeechCandidate]
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    rate = engine.sample_rate
    pair = engine._pair_separator
    wide = engine._wideband
    narrow = engine._blind_separator
    if (
        not 3 <= len(old) <= 5
        or engine.config.max_speakers < 4
        or rate != 16000
        or not 2 * rate <= len(x) <= 8 * rate
        or wide is None
        or not wide.available
        or pair is None
        or not pair.available
        or narrow is None
        or engine._diarizer is None
        or any(c.identity_ambiguous or c.speaker_id for c in old)
        or not consistent_role(engine, x, "speech")
    ):
        return None
    guides = np.stack([c.audio for c in old])
    reducible = high_peels(old, rate)
    for count in (5, 4):
        if count > engine.config.max_speakers or (count == 4 and not reducible):
            continue
        y = recursive_images(x, guides, wide, narrow, rate, count=count)
        if y is None or not explains(x, y, rate):
            continue
        result = _audition(engine, x, old, y, pair)
        if result is not None:
            return result
        # If a fifth waveform was independently recovered but could not be
        # verified, do not discard it by falling through to a smaller count.
        if count == 5:
            return None
    return None
