"""Verify overlapping voices against the gallery using a rival-speaker estimate."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter

from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_guidance import (
    _analyze_local_track,
    _attribute_residual,
    _covers_existing,
)
from .gallery_overlap import _calibrated_masks
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_pair"


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y) / max(float(np.linalg.norm(x) * np.linalg.norm(y)), 1e-12)


def _confirmed_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    target: _SpeechCandidate,
    rival: _SpeechCandidate,
) -> _SpeechCandidate | None:
    extractor = engine._extractor
    assert extractor is not None
    cfg = engine._identity_config
    vector = engine._track_identity_embedding(target)
    if vector is None:
        return None
    rows = profiles.search(vector, top_k=2)
    decision = decide_match(rows, cfg)
    if rows[0]["score"] < decision.threshold - cfg.match_margin or (
        decision.margin is not None and decision.margin < cfg.match_margin
    ):
        return None
    # VoxLock estimates the competing speaker at the project sample rate.
    # Subtracting that estimate gives a second observation of the target,
    # including frequencies above SepFormer's model bandwidth.
    other = extractor.extract(speech, rival.audio)
    if _correlation(other, rival.audio) ** 2 < 0.5:
        return None
    gain = float(speech @ other) / max(float(other @ other), 1e-12)
    remainder = speech - gain * other
    if _correlation(remainder, target.audio) < np.sqrt(0.5):
        return None
    check = _analyze_local_track(engine, remainder, _ORIGIN)
    if check is None:
        return None
    engine._assign_known_identities([check], snapshot=profiles)
    if check.speaker_id != rows[0]["speaker_id"]:
        return None
    result: _SpeechCandidate | None
    if decision.status is RecognitionStatus.IDENTIFIED:
        result = target
    else:
        result = _analyze_local_track(engine, 0.5 * (target.audio + remainder), _ORIGIN)
        if result is None:
            return None
    engine._assign_known_identities([result], snapshot=profiles)
    if result.speaker_id != check.speaker_id:
        return None
    result.origins += ("voxlock:rival_verification",)
    return result


def recover_gallery_pair(
    engine: _DecomposerContext,
    speech: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
    *,
    allow_turn_merges: bool = False,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    rate, cfg = engine.sample_rate, engine.config
    prior_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    if (
        engine._extractor is None
        or engine._blind_separator is None
        or not len(profiles)
        or (len(previous) >= 2 and len(profiles) <= len(prior_names))
        or len(prior_names) >= 2
        or (len(previous) > 2 and not allow_turn_merges)
        or cfg.max_speakers < 2
        or cfg.num_speakers not in (-1, 2)
        or not 2 * engine._identity_config.min_speech_seconds * rate
        <= len(speech)
        <= _WINDOWED_SEPARATION_WINDOW_SECONDS * rate
    ):
        return None
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    level = np.linalg.norm(speech)
    stems = []
    for mask in _calibrated_masks(engine, speech, band):
        if np.linalg.norm(mask) <= 0.075 * level:
            continue
        track = _analyze_local_track(engine, mask, _ORIGIN)
        if track is not None:
            stems.append(track)
    if len(stems) != 2:
        return None
    for index, track in enumerate(stems):
        views = engine._stem_identity_views(track)
        if views is None or (
            float(views[0] @ views[1])
            < float(np.max(views @ stems[1 - index].embedding))
            + engine._engine_config.match_margin
        ):
            return None
    proposed = [
        _confirmed_voice(engine, profiles, speech, track, stems[1 - i])
        for i, track in enumerate(stems)
    ]
    named = {c.speaker_id: c for c in proposed if c is not None}
    if (
        not named
        or not prior_names.issubset(named)
        or (len(previous) >= 2 and prior_names == named.keys())
        or len(named) != sum(c is not None for c in proposed)
    ):
        return None
    tracks = []
    for index, candidate in enumerate(proposed):
        if candidate is None:
            # The other confirmed track is a second estimate of what to
            # remove. Restore speech the native mask suppressed, provided
            # the complement and the mask still describe the same source.
            rest = speech - next(iter(named.values())).audio
            if _correlation(rest, stems[index].audio) < np.sqrt(0.5):
                return None
            other = _analyze_local_track(
                engine, 0.5 * (rest + stems[index].audio), _ORIGIN
            )
            if other is None:
                return None
            candidate = _attribute_residual(engine, profiles, other, named)
            if candidate is None or candidate.speaker_id is not None:
                return None
            candidate.origins += ("voxlock:rival_verification",)
        tracks.append(candidate)
    expected = [c.speaker_id for c in tracks]
    engine._assign_known_identities(tracks, snapshot=profiles)
    if any(
        c.speaker_id != owner or c.identity_ambiguous or c.identity_model is None
        for c, owner in zip(tracks, expected, strict=True)
    ):
        return None
    residual = speech - tracks[0].audio - tracks[1].audio
    if np.linalg.norm(residual) > 0.42 * level:
        return None
    if not _covers_existing(previous, tracks, rate, align_to_clips=allow_turn_merges):
        return None
    return sorted(tracks, key=lambda c: c.start), residual
