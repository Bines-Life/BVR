"""Recover simultaneous speakers by removing independently identified masks."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

from ..audio import normalize_level
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_guidance import (
    _analyze_local_track,
    _attribute_residual,
    _covers_existing,
    _fit_stems,
    _rank_audio,
    _window_layout,
)
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_recursive"


def _owner(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    audio: np.ndarray,
    local_reference: np.ndarray | None = None,
) -> tuple[str | None, float] | None:
    cfg = engine._identity_config
    rate = engine.sample_rate
    speech = [
        audio[s.start_sample : s.end_sample]
        for s in engine._segmenter.segments(normalize_level(audio), rate)
    ]
    count = sum(len(part) for part in speech)
    minimum = max(1, round(cfg.min_speech_seconds * rate))
    if count < minimum:
        return None
    active = np.concatenate(speech)
    probes = (audio, active) if count < len(audio) else (audio,)
    best: tuple[str | None, float] | None = None
    for probe in probes:
        ranked = _rank_audio(engine, profiles, probe, local_reference)
        decision = decide_match(ranked, cfg)
        if decision.status is RecognitionStatus.IDENTIFIED:
            speaker = ranked[0]["speaker_id"]
            if best is not None and speaker != best[0]:
                return None
            strength = ranked[0]["score"] + (decision.margin or 0.0)
            if best is None or strength > best[1]:
                best = (speaker, strength)
    if best is None:
        return None
    if count >= 2 * minimum:
        for half in np.array_split(active, 2):
            ranked = _rank_audio(engine, profiles, half, local_reference)
            if (
                ranked[0]["speaker_id"] != best[0]
                and decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
            ):
                return None
    return best


def _speech_band(audio: np.ndarray) -> np.ndarray:
    """Return SepFormer's 8 kHz input band on the 16 kHz project timeline."""
    return resample_poly(resample_poly(audio, 1, 2), 2, 1)[: len(audio)]


def share_upper_band(
    upper: np.ndarray, stems: np.ndarray, band: np.ndarray, rate: int
) -> np.ndarray:
    """Distribute observed upper-band audio using power in the adjacent band."""
    power = np.maximum(
        uniform_filter1d(
            np.square(sosfilt(band, stems, axis=1)), size=round(0.04 * rate), axis=1
        ),
        0.0,
    )
    return (upper * power / np.maximum(power.sum(axis=0), 1e-12)).astype(np.float32)


def _calibrated_masks(
    engine: _DecomposerContext, residual: np.ndarray, band: np.ndarray
) -> np.ndarray:
    separator = engine._blind_separator
    assert separator is not None
    masks = _fit_stems(separator, residual, rcond=1e-4)
    # The model outputs only frequencies below 4 kHz. Use the observed
    # adjacent band of each simultaneous mask to share the input's upper
    # band. This also removes that speaker's sibilants from the next probe.
    low = _speech_band(residual)
    return masks + share_upper_band(residual - low, masks, band, engine.sample_rate)


@dataclass
class _Assignment:
    sources: dict[str | None, np.ndarray]
    residual: np.ndarray
    score: float
    remaining: float


def _solve_window(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    chunk: np.ndarray,
    limit: int,
    band: np.ndarray,
    local_reference: np.ndarray | None = None,
) -> tuple[dict[str | None, np.ndarray], bool]:
    norm = float(np.linalg.norm(resample_poly(chunk, 1, 2)))
    if norm <= 1e-8:
        return {}, False
    best = _Assignment({}, chunk, 0.0, 1.0)
    best_rank = (0, 0.0)
    beam = [best]
    crowded = False
    for depth in range(limit):
        children = []
        for state in beam:
            masks = _calibrated_masks(engine, state.residual, band)
            levels = np.linalg.norm(masks, axis=1)
            active = levels > 0.075 * norm * np.sqrt(2.0)
            labels = [
                _owner(engine, profiles, mask, local_reference) if keep else None
                for mask, keep in zip(masks, active, strict=True)
            ]
            if depth == 0:
                crowded = bool(
                    np.all(active) and len({q[0] for q in labels if q is not None}) >= 2
                )
            dominant = int(np.argmax(levels))
            if (
                depth
                and labels[dominant] is None
                and levels[dominant] > 0.86 * np.linalg.norm(state.residual)
            ):
                labels[dominant] = _owner(
                    engine, profiles, state.residual, local_reference
                )
            options = [
                (q[0], mask, q[1])
                for q, mask in zip(labels, masks, strict=True)
                if q is not None and q[0] not in state.sources
            ]
            groups = [[item] for item in options]
            if len(options) > 1 and len({name for name, _, _ in options}) == len(
                options
            ):
                groups.append(options)
            for group in groups:
                proposed = dict(state.sources)
                proposed.update((name, mask) for name, mask, _ in group)
                if len(proposed) > limit:
                    continue
                residual = state.residual - sum(mask for _, mask, _ in group)
                remaining = float(np.linalg.norm(resample_poly(residual, 1, 2))) / norm
                if remaining >= 0.99 * state.remaining:
                    continue
                score = state.score + sum(value for _, _, value in group)
                proposal = _Assignment(proposed, residual, score, remaining)
                rank = (len(proposed), score / len(proposed) - 0.4 * remaining)
                if remaining <= 0.42 and rank > best_rank:
                    best, best_rank = proposal, rank
                if (
                    crowded
                    and len(group) == 1
                    and remaining > 0.13
                    and len(proposed) < limit
                ):
                    children.append(proposal)
        # Two orders can reach the same roster. Continue only the stronger
        # one and at most two distinct rosters at each depth.
        seen: set[frozenset[str | None]] = set()
        beam = []
        for item in sorted(
            children, key=lambda c: c.score - 0.4 * c.remaining, reverse=True
        ):
            roster = frozenset(item.sources)
            if roster not in seen:
                seen.add(roster)
                beam.append(item)
            if len(beam) == 2:
                break
        if not beam:
            break
    return best.sources, crowded


def _narrow_embedding(
    engine: _DecomposerContext, track: _SpeechCandidate
) -> np.ndarray | None:
    narrow = _speech_band(track.audio)
    probe = replace(track, audio=narrow)
    cfg = engine._identity_config
    if engine._identity_embedder is engine._embedder and (
        not cfg.use_full_context_embedding or cfg.legacy_raw_context
    ):
        probe.embedding = engine._embed_track(
            narrow, [(a, b) for a, b, _ in track.clips]
        )
    return engine._track_identity_embedding(probe)


def _verify_claims(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: dict[str | None, _SpeechCandidate],
) -> bool:
    """Check the rendered speech and the band actually estimated by SepFormer."""
    proposed = list(tracks.values())
    engine._assign_known_identities(proposed, snapshot=profiles)
    uncertain = []
    for owner, track in tracks.items():
        if track.identity_model is None:
            return False
        if owner is None:
            if track.speaker_id is not None or track.identity_ambiguous:
                return False
            continue
        if track.speaker_id == owner:
            cfg = engine._identity_config
            vector = _narrow_embedding(engine, track)
            if vector is not None:
                ranked = profiles.search(vector, top_k=2)
                if (
                    ranked[0]["speaker_id"] == owner
                    and decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
                ):
                    continue
        uncertain.append(track)
    if not uncertain:
        return True
    if len(uncertain) != 1 or None in tracks:
        return False
    track = uncertain[0]
    views = engine._stem_identity_views(track)
    if views is None:
        return False
    rivals = np.stack([other.embedding for other in proposed if other is not track])
    if (
        float(views[0] @ views[1])
        < float(np.max(views @ rivals.T)) + engine._engine_config.match_margin
    ):
        return False
    track.speaker_id = track.display_name = None
    track.identity_score = None
    track.identity_ambiguous = True
    return True


@dataclass
class _LocalReference:
    track: _SpeechCandidate
    embedding: np.ndarray


def _local_reference(
    engine: _DecomposerContext, previous: list[_SpeechCandidate]
) -> _LocalReference | None:
    anonymous = [track for track in previous if track.speaker_id is None]
    if len(anonymous) != 1 or len(previous) < 2:
        return None
    anchor = anonymous[0]
    if anchor.identity_model is None or engine._stem_identity_views(anchor) is None:
        return None
    vector = engine._track_identity_embedding(anchor)
    return _LocalReference(anchor, l2_normalize(vector)) if vector is not None else None


def _confirm_local_track(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    reference: _LocalReference,
    track: _SpeechCandidate,
    named: dict[str | None, _SpeechCandidate],
) -> bool:
    # Compare on the earlier track's speech intervals. A cleaner estimate can
    # legitimately continue outside a conservative VAD or turn boundary.
    spans = [
        (round(s * engine.sample_rate), round(e * engine.sample_rate))
        for s, e, _ in reference.track.clips
    ]

    def samples(audio: np.ndarray) -> np.ndarray:
        return np.concatenate([audio[a:b] for a, b in spans])

    old = samples(reference.track.audio)
    old_norm = max(float(np.linalg.norm(old)), 1e-9)

    def correlation(other: _SpeechCandidate) -> float:
        y = samples(other.audio)
        return abs(float(old @ y)) / (old_norm * max(float(np.linalg.norm(y)), 1e-9))

    cfg = engine._identity_config
    same = correlation(track)
    if (
        same**2 < 0.5
        or same < max(correlation(c) for c in named.values()) + cfg.match_margin
    ):
        return False
    if engine._stem_identity_views(track) is None:
        return False
    ambiguous = False
    for vector in (
        engine._track_identity_embedding(track),
        _narrow_embedding(engine, track),
    ):
        if vector is None:
            return False
        ranked = profiles.search(vector, top_k=2)
        similarity = float(reference.embedding @ l2_normalize(vector))
        if similarity < max(cfg.match_threshold, ranked[0]["score"] + cfg.match_margin):
            return False
        status = decide_match(ranked, cfg).status
        if (
            status is RecognitionStatus.IDENTIFIED
            and ranked[0]["speaker_id"] not in named
        ):
            return False
        ambiguous |= status is not RecognitionStatus.UNKNOWN
    track.speaker_id = track.display_name = None
    track.identity_score = None
    track.origins += ("gallery:local_reference",)
    track.identity_model = cfg.embedding_model
    track.identity_ambiguous = ambiguous
    return True


def recover_overlapping_tracks(
    engine: _DecomposerContext,
    mixture: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    gallery, separator = engine._gallery, engine._blind_separator
    limit = (
        engine.config.num_speakers
        if engine.config.num_speakers > 0
        else engine.config.max_speakers
    )
    if (
        gallery is None
        or separator is None
        or limit <= separator.num_sources
        or len(mixture)
        < 2 * round(engine._identity_config.min_speech_seconds * engine.sample_rate)
    ):
        return None
    if len(profiles) < separator.num_sources:
        return None
    proposal = _recover_windows(engine, mixture, previous, profiles, limit, None)
    if proposal is not None or len(previous) >= limit:
        return proposal
    reference = _local_reference(engine, previous)
    if reference is None:
        return None
    return _recover_windows(engine, mixture, previous, profiles, limit, reference)


def _recover_windows(
    engine: _DecomposerContext,
    mixture: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
    limit: int,
    reference: _LocalReference | None,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    separator = engine._blind_separator
    assert separator is not None
    rate = engine.sample_rate
    width = min(round(_WINDOWED_SEPARATION_WINDOW_SECONDS * rate), len(mixture))
    starts, taper = _window_layout(len(mixture), width)
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    weights = np.zeros_like(mixture)
    parts: dict[str | None, list[tuple[int, np.ndarray]]] = {}
    crowded = False
    for start in starts:
        chunk = mixture[start : start + width]
        found, saturated = _solve_window(
            engine,
            profiles,
            chunk,
            limit,
            band,
            reference.embedding if reference is not None else None,
        )
        crowded |= saturated
        weights[start : start + width] += taper
        for name, mask in found.items():
            parts.setdefault(name, []).append((start, mask * taper))
    if not crowded or len(parts) < max(separator.num_sources, len(previous) - 1):
        return None
    tracks: dict[str | None, _SpeechCandidate] = {}
    residual = mixture.copy()
    for name, pieces in parts.items():
        audio = np.zeros_like(mixture)
        for start, piece in pieces:
            audio[start : start + width] += piece
        candidate = _analyze_local_track(engine, audio / weights, _ORIGIN)
        if candidate is None:
            continue
        tracks[name] = candidate
        residual -= candidate.audio
        if len(tracks) > limit:
            return None
    if reference is not None and None not in tracks:
        return None
    mixture_norm = np.linalg.norm(resample_poly(mixture, 1, 2))
    rem = resample_poly(residual, 1, 2)
    if len(tracks) < limit and np.linalg.norm(rem) > 0.18 * mixture_norm:
        remainder = engine._analyze_candidate(
            resample_poly(rem, 2, 1)[: len(mixture)], _ORIGIN
        )
        if remainder is not None:
            verified = _attribute_residual(engine, profiles, remainder, tracks)
            if verified is not None and verified.speaker_id not in tracks:
                tracks[verified.speaker_id] = verified
                residual -= verified.audio
    if len(tracks) < max(separator.num_sources + 1, len(previous)) or (
        engine.config.num_speakers > 0 and len(tracks) != limit
    ):
        return None
    proposed = list(tracks.values())
    if reference is None:
        if not _verify_claims(engine, profiles, tracks):
            return None
    else:
        named: dict[str | None, _SpeechCandidate] = {
            k: v for k, v in tracks.items() if k is not None
        }
        if len(proposed) <= len(previous) or not _verify_claims(
            engine, profiles, named
        ):
            return None
        if any(
            old.speaker_id is not None and old.speaker_id not in named
            for old in previous
        ):
            return None
        if any(c.speaker_id != k for k, c in named.items()) or not _confirm_local_track(
            engine, profiles, reference, tracks[None], named
        ):
            return None
    error = np.linalg.norm(resample_poly(residual, 1, 2))
    if error > 0.42 * mixture_norm or not _covers_existing(previous, proposed, rate):
        return None
    if len(proposed) == len(previous):
        previous_residual = mixture.copy()
        for old in previous:
            previous_residual -= old.audio
        if error > 0.85 * np.linalg.norm(resample_poly(previous_residual, 1, 2)):
            return None
    proposed.sort(key=lambda c: c.start)
    return proposed, residual
