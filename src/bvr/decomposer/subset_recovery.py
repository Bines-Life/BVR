"""Retry voices that a conventional mono export still combines in the same recording."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..errors import BvrError
from .context import _DecomposerContext
from .four_activity import explains
from .recursive_four import affinity
from .residual_windows import contains_two_voices
from .stereo_recovery import _restore_turn_edges
from .subset_activity import activity_support, observed_overlaps
from .subset_audition import corroborated_pairs
from .subset_refinement import refine_subsets
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

ORIGIN = "mono:verified_subsets"


def _consider(engine, x, old, signals):
    rate = engine.sample_rate
    if not explains(x, signals, rate):
        return None
    tracks = []
    for v in signals:
        c = engine._analyze_candidate(v, ORIGIN)
        if c is None:
            return None
        tracks.append(_restore_turn_edges(c, v, rate, engine.config.fade_ms))
    # Keep a reliably isolated output, including its exact waveform and clips.
    # If that audio fails the same checks, leave the previous export alone.
    corr = affinity(
        np.stack([c.audio for c in old]), np.stack([c.audio for c in tracks])
    )
    ids, order = linear_sum_assignment(-corr)
    for i, j in zip(ids, order, strict=True):
        if corr[i, j] > 0.955 and np.max(abs(np.delete(corr[i], j))) < 0.13:
            tracks[j] = old[i]
    z = np.stack([c.audio for c in tracks])
    if not explains(x, z, rate) or not all(
        consistent_role(engine, c.audio, "speech") for c in tracks
    ):
        return None
    if not activity_support(engine, x, tracks) or not corroborated_pairs(
        x, z, engine._pair_separator, engine._wideband, engine._blind_separator, rate
    ):
        return None
    engine._assign_known_identities([c for c in tracks if ORIGIN in c.origins])
    known = [c.speaker_id for c in tracks if c.speaker_id]
    if any(c.identity_ambiguous for c in tracks) or len(known) != len(set(known)):
        return None
    rest = [i for i in range(len(z)) if i not in order]
    return [tracks[i] for i in (*order, *rest)], x - z.sum(0)


def recover_subsets(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    cfg = engine.config
    rate = engine.sample_rate
    if (
        cfg.num_speakers != -1
        or engine._music_first_state is not None
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.continuous_sepformer_stems
        or not 1 <= len(old) < min(5, cfg.max_speakers)
        or not 2 * rate <= len(x) <= 10 * rate
        or rate != 16000
        or cfg.max_speakers < 4
        or any(c.speaker_id or c.identity_ambiguous for c in old)
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
        or engine._pair_separator is None
        or not engine._pair_separator.available
        or engine._wideband is None
        or not engine._wideband.available
    ):
        return None
    try:
        if not consistent_role(engine, x, "speech") or not observed_overlaps(engine, x):
            return None
        # A strong residual alone is common with echoes, ambience and fricatives.
        if not contains_two_voices(engine, old):
            return None
        for count in range(max(4, len(old) + 1), min(cfg.max_speakers, 5) + 1):
            for y in refine_subsets(
                x, count, engine._blind_separator, engine._pair_separator, rate
            ):
                accepted = _consider(engine, x, old, y)
                if accepted is not None:
                    return accepted
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None
    return None
