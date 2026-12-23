"""Verify overlapping voices against the gallery using a rival-speaker estimate."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter

from ..errors import BvrError
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_anchor import recover_anchored_group
from .gallery_complement import recover_gallery_complement
from .gallery_guidance import (
    _analyze_local_track,
    _attribute_residual,
    _covers_existing,
)
from .gallery_rate import (
    PeelState,
    rate_masks,
    recover_rate_crowd,
    recover_rate_pair,
    recover_split_voice,
)
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_pair"
_MODEL_ERRORS = (BvrError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError)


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
    origin = "voxlock:rival_verification"
    if _correlation(other, rival.audio) ** 2 >= 0.5:
        gain = float(speech @ other) / max(float(other @ other), 1e-12)
        remainder = speech - gain * other
    elif decision.status is RecognitionStatus.IDENTIFIED:
        # A brief rival can be a poor conditioning sample. A direct target
        # estimate must confirm both the mask waveform and its existing name.
        remainder = extractor.extract(speech, target.audio)
        origin = "voxlock:target_verification"
    else:
        return None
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
    result.origins += (origin,)
    return result


def _verify_unresolved_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    mask: _SpeechCandidate,
    remainder: np.ndarray,
    anchor: _SpeechCandidate,
) -> bool:
    """Check that two estimates agree on the voice even if its name is uncertain."""
    check = _analyze_local_track(engine, remainder, _ORIGIN)
    if check is None:
        return False
    sim, _, margin = engine._target_match(
        check.embedding, mask.embedding, [anchor.embedding]
    )
    cfg = engine._engine_config
    if sim < cfg.match_threshold or margin is None or margin < cfg.match_margin:
        return False
    for probe in (check, mask):
        engine._assign_known_identities([probe], snapshot=profiles)
        if probe.identity_model is None:
            return False
    return mask.speaker_id is None or mask.speaker_id != check.speaker_id


def recover_short_gallery_tracks(
    engine: _DecomposerContext,
    speech: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
    *,
    allow_turn_merges: bool = False,
    allow_dense: bool = True,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    rate, cfg = engine.sample_rate, engine.config
    separator = engine._blind_separator
    if (
        separator is None
        or not len(profiles)
        or not 2 * engine._identity_config.min_speech_seconds * rate
        <= len(speech)
        <= _WINDOWED_SEPARATION_WINDOW_SECONDS * rate
    ):
        return None
    prior_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    limit = cfg.num_speakers if cfg.num_speakers > 0 else cfg.max_speakers
    pair_allowed = limit >= 2 and cfg.num_speakers in (-1, 2) and len(prior_names) < 2
    try_pair = (
        pair_allowed
        and (len(previous) < 2 or len(profiles) > len(prior_names))
        and (len(previous) <= 2 or allow_turn_merges)
    )
    try_crowd = (
        allow_dense
        and limit > separator.num_sources
        and len(profiles) >= separator.num_sources
        and len(previous) <= separator.num_sources
    )
    try_complement = allow_dense and pair_allowed and 1 <= len(previous) <= 2
    if not (try_pair or try_crowd or try_complement):
        return None
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    stems = rate_masks(engine, speech, band, alternate=False)
    group_error = None
    if try_crowd and len(stems) == separator.num_sources:
        states: list[PeelState] | None = (
            []
            if len(previous) >= 3 or any(c.speaker_id is None for c in previous)
            else None
        )
        crowd = recover_rate_crowd(
            engine, profiles, speech, stems, previous, band, limit, states=states
        )
        if crowd is not None:
            return crowd
        if states:
            try:
                group = recover_anchored_group(
                    engine, profiles, speech, states, previous, band, limit
                )
            except _MODEL_ERRORS as exc:
                group_error = exc
            else:
                if group is not None:
                    return group
    first = None
    if try_pair and len(stems) == 2:
        first = _recover_two_masks(
            engine, profiles, speech, stems, previous, band, allow_turn_merges
        )
    elif try_pair and allow_dense and len(stems) == 3 and len(previous) == 1:
        first = recover_split_voice(engine, profiles, speech, stems, previous[0], band)
    if try_complement:
        try:
            completed = recover_gallery_complement(
                engine, profiles, speech, stems, first[0] if first else previous, band
            )
        except _MODEL_ERRORS:
            if first is None:
                raise
        else:
            if completed is not None:
                return completed
    if first is None and group_error is not None:
        raise group_error
    return first


def _recover_two_masks(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    original = None
    vox_error = None
    if engine._extractor is not None:
        try:
            original = _recover_vox_pair(
                engine, profiles, speech, stems, previous, allow_turn_merges
            )
        except _MODEL_ERRORS as exc:
            vox_error = exc
    anchors = original[0] if original else previous
    old_names = {c.speaker_id for c in anchors if c.speaker_id is not None}
    if len(anchors) >= 2 and len(old_names) >= min(2, len(profiles)):
        return original
    minimum = engine._identity_config.min_speech_seconds
    if all(c.duration >= minimum for c in stems):
        try:
            extra = recover_rate_pair(
                engine,
                profiles,
                speech,
                stems,
                anchors,
                band,
                allow_turn_merges=allow_turn_merges,
            )
        except _MODEL_ERRORS:
            if original is None:
                raise
        else:
            if extra is not None:
                return extra
    if vox_error is not None:
        raise vox_error
    return original


def _recover_vox_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    prior_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    min_probe = engine._engine_config.min_speech_seconds
    short = [track.duration < 2 * min_probe for track in stems]
    if all(short) or any(track.duration < min_probe for track in stems):
        return None
    for index, track in enumerate(stems):
        if short[index]:
            continue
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
            anchor = next(iter(named.values()))
            rest = speech - anchor.audio
            if _correlation(rest, stems[index].audio) < np.sqrt(0.5):
                return None
            other = _analyze_local_track(
                engine, 0.5 * (rest + stems[index].audio), _ORIGIN
            )
            if other is None:
                return None
            candidate = _attribute_residual(engine, profiles, other, named)
            if candidate is None or candidate.speaker_id is not None:
                if not _verify_unresolved_voice(
                    engine, profiles, stems[index], rest, anchor
                ):
                    return None
                candidate = other
                candidate.speaker_id = candidate.display_name = (
                    candidate.identity_score
                ) = None
                candidate.identity_ambiguous = True
            candidate.origins += tuple(
                tag for tag in anchor.origins if tag.startswith("voxlock:")
            )
        tracks.append(candidate)
    expected = [c.speaker_id for c in tracks]
    withheld = [c.identity_ambiguous for c in tracks]
    engine._assign_known_identities(tracks, snapshot=profiles)
    for track, owner, uncertain in zip(tracks, expected, withheld, strict=True):
        if track.identity_model is None:
            return None
        if uncertain:
            track.speaker_id = track.display_name = track.identity_score = None
            track.identity_ambiguous = True
        elif track.speaker_id != owner:
            return None
    residual = speech - tracks[0].audio - tracks[1].audio
    if np.linalg.norm(residual) > 0.42 * np.linalg.norm(speech):
        return None
    if not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=allow_turn_merges
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual
