"""Use enrolled identities to assemble local blind separation outputs."""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy.signal import resample_poly

from ..audio import normalize_level
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..separation import SepFormerSeparator
from ..types import RecognitionStatus
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_guided"


def corroborate_local_names(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: list[_SpeechCandidate],
) -> int:
    """Recheck names used to select and assemble the separator windows themselves."""
    if len(profiles) < 3 or not profiles.enrollments:
        return 0
    rejected = []
    cfg = engine._identity_config
    for track in tracks:
        owner = track.speaker_id
        if not owner or track.origins != (_ORIGIN,):
            continue
        vector = engine._track_identity_embedding(track)
        if vector is None:
            continue
        rows = profiles.search(vector, top_k=2)
        top = rows[0]
        if (
            top["speaker_id"] != owner
            or top["threshold"] is not None
            or top["gallery_threshold"] is not None
        ):
            continue
        if profiles.supports_centered(
            vector, owner, cfg.match_threshold, cfg.match_margin
        ):
            continue
        gap = profiles.enrollment_margin(vector, owner)
        if gap is not None and gap < cfg.match_margin:
            rejected.append(track)
    for track in rejected:
        track.speaker_id = track.display_name = track.identity_score = None
        track.identity_ambiguous = True
    return len(rejected)


def _rank_audio(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    audio: np.ndarray,
    local_reference: np.ndarray | None = None,
) -> list[dict]:
    cfg = engine._identity_config
    piece = normalize_level(
        audio,
        target_rms_dbfs=cfg.target_rms_dbfs,
        peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
    )
    vector = engine._identity_embedder.embed(piece, engine.sample_rate)
    ranked = gallery.search(vector, top_k=2)
    if local_reference is not None:
        # A file-local speaker competes for the same mask and runner-up margin.
        # None carries no enrolled identity outside this search.
        score = float(local_reference @ l2_normalize(vector))
        ranked.append({"speaker_id": None, "score": score})
        ranked.sort(key=lambda row: row["score"], reverse=True)
        return ranked[:2]
    return ranked


def _local_owner(
    engine: _DecomposerContext, gallery: GallerySearchSnapshot, stem: np.ndarray
) -> str | None:
    cfg = engine._identity_config
    width = round(cfg.embedding_window_seconds * engine.sample_rate)
    last = max(0, len(stem) - width)
    owner = None
    for start in dict.fromkeys((0, last // 2, last)):
        probe = stem[start : start + width]
        if not np.any(probe):
            continue
        ranked = _rank_audio(engine, gallery, probe)
        if decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED:
            speaker = ranked[0]["speaker_id"]
            if owner is not None and speaker != owner:
                return None
            owner = speaker
    return owner


def _covers_existing(
    previous: list[_SpeechCandidate],
    proposed: list[_SpeechCandidate],
    rate: int,
    *,
    align_to_clips: bool = False,
    gain_window_seconds: float = 0.5,
) -> bool:
    """Protect existing voices, including anonymous ones, at local mixture gains."""
    if not previous:
        return True
    error = np.zeros(len(previous))
    energy = np.zeros(len(previous))
    hop = max(1, round(rate * gain_window_seconds))
    length = len(previous[0].audio)
    edges = {*range(0, length, hop), length}
    if align_to_clips:
        # A turn slice switches to zero at its boundary even while the same
        # speaker continues on the next slice. Fit each side independently.
        edges.update(
            max(0, min(length, round(t * rate)))
            for c in previous
            for start, end, _ in c.clips
            for t in (start, end)
        )
    for start, end in pairwise(sorted(edges)):
        span = slice(start, end)
        anchors = np.stack([c.audio[span] for c in proposed], axis=1).astype(np.float64)
        observed = np.stack([c.audio[span] for c in previous], axis=1).astype(
            np.float64
        )
        gain, *_ = np.linalg.lstsq(anchors, observed, rcond=1e-3)
        error += np.sum(np.square(observed - anchors @ gain), axis=0)
        energy += np.sum(np.square(observed), axis=0)
    return bool(np.all(error <= 0.25 * energy))


def _attribute_residual(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    candidate: _SpeechCandidate,
    named: dict[str | None, _SpeechCandidate],
) -> _SpeechCandidate | None:
    """Check if the remaining speech consistently belongs to one person."""
    rate, cfg = engine.sample_rate, engine._identity_config
    speech = np.concatenate(
        [
            candidate.audio[round(s * rate) : round(e * rate)]
            for s, e, _ in candidate.clips
        ]
    )
    minimum = round(cfg.min_speech_seconds * rate)
    if len(speech) < minimum or len(speech) > round(
        cfg.full_context_max_seconds * rate
    ):
        return None
    pooled = _rank_audio(engine, gallery, speech)
    status = decide_match(pooled, cfg).status
    if status is RecognitionStatus.AMBIGUOUS:
        return None
    owner = pooled[0]["speaker_id"] if status is RecognitionStatus.IDENTIFIED else None
    if len(speech) < 2 * minimum:
        # A short utterance cannot provide two independent probes. For a
        # previously found owner, the assembled track provides the other one.
        if owner is None or owner not in named:
            return None
        anchor = named[owner]
        rival_embeddings = [
            track.embedding for name, track in named.items() if name != owner
        ]
        similarity, _, margin = engine._target_match(
            candidate.embedding, anchor.embedding, rival_embeddings
        )
        if similarity < engine._engine_config.match_threshold or (
            margin is not None and margin < engine._engine_config.match_margin
        ):
            return None
        anchor_vector = engine._track_identity_embedding(anchor)
        if anchor_vector is None:
            return None
        ranked = gallery.search(anchor_vector, top_k=2)
        if (
            ranked[0]["speaker_id"] != owner
            or decide_match(ranked, cfg).status is not RecognitionStatus.IDENTIFIED
        ):
            return None
        candidate.speaker_id = owner
        return candidate
    if owner is None:
        # Reuse the independent stem probes from blind recovery. Both must be
        # closer to one another than to any voice subtracted from the mixture.
        views = engine._stem_identity_views(candidate)
        if views is None or not named:
            return None
        rivals = np.stack([track.embedding for track in named.values()])
        if (
            float(views[0] @ views[1])
            < float(np.max(views @ rivals.T)) + engine._engine_config.match_margin
        ):
            return None
    count = max(2, int(np.ceil(len(speech) / (cfg.embedding_window_seconds * rate))))
    confirmed = False
    for part in np.array_split(speech, count):
        ranked = _rank_audio(engine, gallery, part)
        decision = decide_match(ranked, cfg)
        if owner is None:
            if decision.status is not RecognitionStatus.UNKNOWN:
                return None
        elif (
            ranked[0]["speaker_id"] != owner
            or decision.status is RecognitionStatus.AMBIGUOUS
        ):
            return None
        confirmed |= decision.status is RecognitionStatus.IDENTIFIED
    if owner is not None and not confirmed:
        return None
    candidate.speaker_id = owner
    return candidate


def _window_layout(length: int, win: int) -> tuple[list[int], np.ndarray]:
    hop = max(1, win // 2)
    starts = list(range(0, length - win + 1, hop))
    if starts[-1] + win < length:
        starts.append(length - win)
    taper = np.maximum(0.04, np.sin(np.pi * (np.arange(win) + 0.5) / win) ** 2).astype(
        np.float32
    )
    return starts, taper


def _fit_stems(
    separator: SepFormerSeparator, chunk: np.ndarray, rcond: float
) -> np.ndarray:
    """Fit all channels jointly to the input's gain and polarity."""
    raw = np.stack(separator.separate(chunk), axis=1)
    gains, *_ = np.linalg.lstsq(raw.astype(np.float64), chunk, rcond=rcond)
    return (raw * gains.astype(np.float32)).T


def _local_pieces(
    engine: _DecomposerContext,
    separator: SepFormerSeparator,
    profiles: GallerySearchSnapshot,
    mixture: np.ndarray,
    win: int,
) -> tuple[dict[str, list[tuple[int, np.ndarray]]], np.ndarray]:
    starts, taper = _window_layout(len(mixture), win)
    weights = np.zeros_like(mixture)
    pieces: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for start in starts:
        chunk = mixture[start : start + win]
        weights[start : start + win] += taper
        chunk_norm = np.linalg.norm(chunk)
        if chunk_norm <= 1e-8:
            continue
        for stem in _fit_stems(separator, chunk, rcond=1e-5):
            if np.linalg.norm(stem) < 0.045 * chunk_norm:
                continue
            owner = _local_owner(engine, profiles, stem)
            if owner is not None:
                pieces[owner].append((start, stem * taper))

    return pieces, weights


def _analyze_local_track(
    engine: _DecomposerContext, audio: np.ndarray, origin: str = _ORIGIN
) -> _SpeechCandidate | None:
    rate = engine.sample_rate
    candidate = engine._analyze_candidate(audio, origin)
    if candidate is None:
        return None
    # A VAD boundary can cut a word in a locally identified mask. Retain
    # energy-backed intervals touching a confirmed speech clip.
    intervals = [
        (start, end)
        for start, end in _frame_activity_intervals(audio, rate)
        if any(start < right and end > left for left, right, _ in candidate.clips)
    ]
    if intervals:
        candidate.audio = _fade_regions(
            audio, rate, intervals, fade_ms=engine.config.fade_ms
        )
        candidate.clips = tuple((s, e, candidate.confidence) for s, e in intervals)
        candidate.embedding = engine._embed_track(candidate.audio, intervals)
    return candidate


def recover_gallery_tracks(
    engine: _DecomposerContext,
    mixture: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    gallery, separator = engine._gallery, engine._blind_separator
    rate = engine.sample_rate
    win = 3 * rate
    limit = (
        engine.config.num_speakers
        if engine.config.num_speakers > 0
        else engine.config.max_speakers
    )
    if (
        gallery is None
        or separator is None
        or len(previous) >= limit
        or len(mixture) <= win
    ):
        return None

    if len(profiles) < 2 or len(profiles) + 1 <= len(previous):
        return None

    pieces, weights = _local_pieces(engine, separator, profiles, mixture, win)
    if len(pieces) < max(2, len(previous)):
        return None
    unassigned = mixture.copy()
    tracks: dict[str | None, _SpeechCandidate] = {}
    for owner, spans in pieces.items():
        audio = np.zeros_like(mixture)
        for start, piece in spans:
            audio[start : start + win] += piece
        audio /= weights
        candidate = _analyze_local_track(engine, audio)
        if candidate is None:
            continue
        unassigned -= audio
        tracks[owner] = candidate
        if len(tracks) > limit:
            return None

    source = resample_poly(mixture, 1, 2)
    source_energy = np.dot(source, source)
    rem = resample_poly(unassigned, 1, 2)
    if len(tracks) >= 2 and np.dot(rem, rem) > 0.035 * source_energy:
        remainder = engine._analyze_candidate(
            resample_poly(rem, 2, 1)[: len(mixture)], _ORIGIN
        )
        if remainder is not None:
            verified = _attribute_residual(engine, profiles, remainder, tracks)
            if verified is not None:
                residual_id = verified.speaker_id
                if residual_id in tracks:
                    merged = engine._analyze_candidate(
                        tracks[residual_id].audio + verified.audio, _ORIGIN
                    )
                    if merged is not None:
                        tracks[residual_id] = merged
                elif len(tracks) < limit:
                    tracks[residual_id] = verified
    proposed = list(tracks.values())
    if len(proposed) < max(2, len(previous) + 1) or (
        engine.config.num_speakers > 0 and len(proposed) != engine.config.num_speakers
    ):
        return None
    engine._assign_known_identities(proposed, snapshot=profiles)
    if any(
        candidate.speaker_id != owner
        or candidate.identity_ambiguous
        or candidate.identity_model is None
        for owner, candidate in tracks.items()
    ):
        return None
    residual = mixture.copy()
    for candidate in proposed:
        residual -= candidate.audio
    # SepFormer operates at 8 kHz. Compare the rendered proposals with all
    # speech-band input energy, including voices missing from the database.
    rem = resample_poly(residual, 1, 2)
    if np.dot(rem, rem) > 0.20 * source_energy or not _covers_existing(
        previous, proposed, rate
    ):
        return None
    proposed.sort(key=lambda c: c.start)
    return proposed, residual
