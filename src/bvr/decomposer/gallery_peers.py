"""Verify a remaining gallery name by separating it beside each known peer."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import butter

from ..config import EngineConfig
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_native import _alignment, _set_name
from .gallery_rate import _Match, _matrix, _probe, rate_masks
from .types import _SpeechCandidate


@dataclass(frozen=True)
class _Witness:
    target: _Match
    individually_verified: bool
    unassigned_channels: int


def _witness(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    audio: np.ndarray,
    band: np.ndarray,
    waves: np.ndarray,
    expected: list[tuple[int, str, np.ndarray]],
) -> _Witness | None:
    cfg = engine._identity_config
    fallback = None
    for shifted in (False, True):
        masks = rate_masks(engine, audio, band, alternate=shifted)
        if len(masks) < len(expected) or len(masks) < 2:
            continue
        correlations = waves @ _matrix(masks, voice=False).T
        votes: list[_Match] = []
        individually_verified = True
        for i, owner, reference in expected:
            j = int(correlations[i].argmax())
            if not _alignment(correlations, i, j, np.sqrt(0.5), cfg.match_margin):
                break
            vote = _probe(engine, gallery, masks[j])
            if (
                vote is None
                or vote.top != owner
                or vote.status
                not in (RecognitionStatus.IDENTIFIED, RecognitionStatus.AMBIGUOUS)
                or float(l2_normalize(vote.vector) @ reference) < cfg.match_threshold
            ):
                break
            margin = gallery.enrollment_margin(vote.vector, owner)
            if margin is None:
                break
            if (
                vote.status is not RecognitionStatus.IDENTIFIED
                or margin < cfg.match_margin
            ):
                # Only the first (target) channel of a paired mixture can be
                # corroborated across runs. Its named peer must pass on its own.
                if votes or len(expected) == 1:
                    break
                individually_verified = False
            votes.append(vote)
        else:
            witness = _Witness(
                votes[0], individually_verified, len(masks) - len(expected)
            )
            if individually_verified:
                return witness
            if fallback is None:
                fallback = witness
    return fallback


def _consistent_without_each_witness(
    gallery: GallerySearchSnapshot, config: EngineConfig, votes: list[_Match]
) -> bool:
    """Require the other mixture conditions to confirm the target without each view."""
    owner = votes[0].top
    vectors = np.stack([l2_normalize(vote.vector) for vote in votes])
    total = vectors.sum(axis=0, dtype=np.float64)
    for vector in vectors:
        other_views = total - vector
        if np.linalg.norm(other_views) <= 1e-12:
            return False
        query = l2_normalize(other_views)
        ranked = gallery.search(query, top_k=2)
        decision = decide_match(ranked, config)
        if (
            ranked[0]["speaker_id"] != owner
            or decision.status is not RecognitionStatus.IDENTIFIED
        ):
            return False
        gap = gallery.enrollment_margin(query, owner)
        if (
            gap is None
            or gap < config.match_margin
            or not gallery.supports_centered(
                query, owner, decision.threshold, config.match_margin
            )
        ):
            return False
    return True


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
    witnesses = [original]
    # Leaving a different peer beside the target changes the separator input.
    # Each run must return two distinct matching waveforms, including that peer.
    for peer_evidence in peers:
        paired = remaining + tracks[peer_evidence[0]].audio
        check = _witness(engine, gallery, paired, band, waves, [target, peer_evidence])
        if check is None:
            return None
        witnesses.append(check)
    votes = [w.target for w in witnesses]
    if not any(vote.supported for vote in votes):
        return None
    origin = "gallery:peer_verified"
    if not all(w.individually_verified for w in witnesses):
        # An extra active channel contradicts the two-speaker interpretation
        # of that paired mixture. Pooling could hide an unresolved third voice.
        if any(w.unassigned_channels for w in witnesses[1:]):
            return None
        if not _consistent_without_each_witness(
            gallery, engine._identity_config, votes
        ):
            return None
        origin = "gallery:peer_consensus"
    result = tracks.copy()
    named = _set_name(track, original.target, engine._identity_config.embedding_model)
    result[i] = replace(named, origins=(*named.origins, origin))
    return result
