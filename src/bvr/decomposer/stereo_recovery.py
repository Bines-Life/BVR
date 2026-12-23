"""Verify two independent speech sources before accepting a stereo demix."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .stereo_cues import stereo_pan_pair
from .stereo_validation import (
    _distinct_voices,
    _guide_order,
    _shared_residual,
    _simultaneous,
    _speech_excerpts,
)
from .types import _SpeechCandidate

STEREO_ORIGIN = "stereo:verified_positions"


def _restore_turn_edges(
    c: _SpeechCandidate, audio: np.ndarray, rate: int, fade_ms: float
) -> _SpeechCandidate:
    """Recover audible onsets/tails contiguous with VAD hits before speech verification."""
    activity = _frame_activity_intervals(
        audio,
        rate,
        frame_ms=40,
        hop_ms=20,
        relative_floor_db=35,
        absolute_floor_dbfs=-58,
        min_duration_seconds=0.06,
        merge_gap_seconds=0.12,
    )
    # Don't create speech clips for isolated sounds or bridge arbitrary gaps.
    spans = [(lo, hi) for lo, hi, _ in c.clips]
    j = 0
    for lo, hi, _ in c.clips:
        while j < len(activity) and activity[j][1] <= lo:
            j += 1
        k = j
        while k < len(activity) and activity[k][0] < hi:
            start, end = activity[k]
            if min(hi, end) - max(lo, start) >= 0.04:
                spans.append((max(start, lo - 0.45), min(end, hi + 0.45)))
            k += 1
    spans = merge_intervals(spans)
    return replace(
        c,
        audio=_fade_regions(audio, rate, spans, fade_ms=fade_ms),
        clips=tuple((lo, hi, c.confidence) for lo, hi in spans),
    )


def recover_stereo_speakers(
    engine: _DecomposerContext,
    master: MasterAudio,
    mixture_scaled: np.ndarray,
    gain: float,
    guides: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    cfg = engine.config
    if (
        master.channels != 2
        or len(guides) not in (1, 2)
        or cfg.num_speakers not in (-1, 2)
        or cfg.max_speakers < 2
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or engine._semantic is None
        or engine._music_first_state is not None
    ):
        return None
    pans = stereo_pan_pair(master)
    if pans is None:
        return None
    side = (
        remove_dc(
            _resample(
                0.5 * (master.samples[:, 0] - master.samples[:, 1]),
                master.sample_rate,
                engine.sample_rate,
            )
        )
        * gain
    )
    if len(side) != len(mixture_scaled):
        return None
    first = (side - pans[1] * mixture_scaled) / (pans[0] - pans[1])
    images = (first, mixture_scaled - first)
    recovered = []

    def two_voices(pair: list[_SpeechCandidate]) -> bool:
        va, vb = (_speech_excerpts(engine, c) for c in pair)
        return (
            va is not None
            and vb is not None
            and _distinct_voices(
                va,
                vb,
                engine._engine_config.match_threshold,
                cfg.extraction_consistency_margin,
            )
        )

    try:
        for audio in images:
            c = engine._analyze_candidate(audio, STEREO_ORIGIN)
            if c is None:
                return None
            recovered.append(c)
        if not _simultaneous(
            recovered[0].audio, recovered[1].audio, engine.sample_rate
        ) or not two_voices(recovered):
            return None
        # A quiet onset can destabilize a short verification excerpt. Keep
        # the verified VAD spans if their optional extensions fail validation.
        extended = [
            _restore_turn_edges(c, audio, engine.sample_rate, cfg.fade_ms)
            for c, audio in zip(recovered, images, strict=True)
        ]
        if any(
            a.clips != b.clips for a, b in zip(recovered, extended, strict=True)
        ) and two_voices(extended):
            recovered = extended
    except (BvrError, OSError, ValueError, RuntimeError):
        return None
    engine._assign_known_identities(recovered)
    a, b = recovered
    if a.speaker_id is not None and a.speaker_id == b.speaker_id:
        return None
    order = _guide_order(guides, recovered, engine.sample_rate)
    if order is None:
        return None
    result = [recovered[i] for i in order]
    if len(guides) == 2 and _shared_residual(guides, result, engine.sample_rate):
        return None
    # Distinguish upstream models used for corroboration from the stereo
    # waveform that actually supplies these exported stems.
    guide_origins = tuple(
        dict.fromkeys(f"guide:{o}" for g in guides for o in g.origins)
    )
    for c in result:
        c.origins = (*c.origins, *guide_origins)
    return result
