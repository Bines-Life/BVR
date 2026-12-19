"""Verify a remaining gallery name by separating it beside each known peer."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import butter

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_native import _alignment, _set_name
from .gallery_rate import _Match, _matrix, _probe, rate_masks
from .types import _SpeechCandidate


def _witness(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    audio: np.ndarray,
    band: np.ndarray,
    waves: np.ndarray,
    expected: list[tuple[int, str, np.ndarray]],
) -> _Match | None:
    cfg = engine._identity_config
    for shifted in (False, True):
        masks = rate_masks(engine, audio, band, alternate=shifted)
        if len(masks) < len(expected) or len(masks) < 2:
            continue
        correlations = waves @ _matrix(masks, voice=False).T
        votes = []
        for i, owner, reference in expected:
            j = int(correlations[i].argmax())
            if not _alignment(correlations, i, j, np.sqrt(0.5), cfg.match_margin):
                break
            vote = _probe(engine, gallery, masks[j])
            if (
                vote is None
                or vote.top != owner
                or vote.status is not RecognitionStatus.IDENTIFIED
                or float(l2_normalize(vote.vector) @ reference) < cfg.match_threshold
            ):
                break
            margin = gallery.enrollment_margin(vote.vector, owner)
            if margin is None or margin < cfg.match_margin:
                break
            votes.append(vote)
        else:
            return votes[0]
    return None


def confirm_remaining_identity(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    mixture: np.ndarray,
    tracks: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    anonymous = [i for i, tr in enumerate(tracks) if tr.speaker_id is None]
    names = {tr.speaker_id for tr in tracks if tr.speaker_id is not None}
    rate = engine.sample_rate
    if (
        len(anonymous) != 1
        or len(names) < 2
        or len(names) != len(tracks) - 1
        or len(gallery) <= len(names)
        or not gallery.enrollments
        or len(mixture) > round(_WINDOWED_SEPARATION_WINDOW_SECONDS * rate)
    ):
        return None
    i = anonymous[0]
    track = tracks[i]
    raw = _probe(engine, gallery, track)
    if raw is None or raw.top in names:
        return None
    remaining = mixture.copy()
    peers = []
    for j, peer in enumerate(tracks):
        if peer.speaker_id is None:
            continue
        known = _probe(engine, gallery, peer)
        if (
            known is None
            or known.top != peer.speaker_id
            or known.status is not RecognitionStatus.IDENTIFIED
        ):
            return None
        remaining -= peer.audio
        peers.append((j, known.top, l2_normalize(known.vector)))
    if raw.status is not RecognitionStatus.IDENTIFIED:
        intervals = [(a, b) for a, b, _ in track.clips]
        complement = replace(
            track, audio=remaining, embedding=engine._embed_track(remaining, intervals)
        )
        vote = _probe(engine, gallery, complement)
        if (
            vote is None
            or vote.top != raw.top
            or vote.status is not RecognitionStatus.IDENTIFIED
        ):
            return None
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    waves = _matrix(tracks, voice=False)
    target = (i, raw.top, l2_normalize(raw.vector))
    original = _witness(engine, gallery, mixture, band, waves, [target])
    if original is None:
        return None
    centered = original.supported
    # Leaving a different peer beside the target changes the separator input.
    # Each run must return two distinct matching waveforms, including that peer.
    for peer_evidence in peers:
        paired = remaining + tracks[peer_evidence[0]].audio
        check = _witness(engine, gallery, paired, band, waves, [target, peer_evidence])
        if check is None:
            return None
        centered |= check.supported
    if not centered:
        return None
    result = tracks.copy()
    named = _set_name(track, original, engine._identity_config.embedding_model)
    result[i] = replace(named, origins=(*named.origins, "gallery:peer_verified"))
    return result
