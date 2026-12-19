"""Complete a short pair by subtracting a repeatable mask of an existing voice."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_pair_identity import match_complement_tracks
from .gallery_rate import _matrix, _probe, rate_masks
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_complement"
_WAVE_FLOOR = np.sqrt(0.5)


def _remainder_pair(
    engine: _DecomposerContext,
    speech: np.ndarray,
    old: _SpeechCandidate,
    masks: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    waves = _matrix(masks, voice=False)
    scores = (waves @ _matrix([old], voice=False).T)[:, 0]
    i = int(np.argmax(scores))
    if scores[i] < max(
        _WAVE_FLOOR, max(np.delete(scores, i)) + engine._engine_config.match_margin
    ):
        return None
    primary = replace(masks[i], origins=(_ORIGIN,))
    remainder = _analyze_local_track(engine, speech - primary.audio, _ORIGIN)
    if remainder is None:
        return None
    # Two complements can agree simply because they share the input. Require
    # a different actual separator channel to carry this voice at each rate.
    support = (waves @ _matrix([remainder], voice=False).T)[:, 0]
    if max(np.delete(support, i)) < max(
        _WAVE_FLOOR, support[i] + engine._engine_config.match_margin
    ):
        return None
    return [primary, remainder]


def _name_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    pair: list[_SpeechCandidate],
    other: list[_SpeechCandidate],
) -> bool:
    cfg = engine._engine_config
    for voice, minimum in ((False, _WAVE_FLOOR), (True, cfg.match_threshold)):
        cross = _matrix(pair, voice=voice) @ _matrix(other, voice=voice).T
        if min(np.diag(cross)) < max(
            minimum, max(cross[0, 1], cross[1, 0]) + cfg.match_margin
        ):
            return False
    for estimates in (pair, other):
        engine._assign_known_identities(estimates, snapshot=profiles)
    if not _confirmed_claim(engine, profiles, pair, other, 1):
        return False
    if not _confirmed_claim(engine, profiles, pair, other, 0):
        first = pair[0]
        if first.identity_model is None or other[0].identity_model is None:
            return False
        first.identity_ambiguous |= (
            first.speaker_id is not None
            or other[0].identity_ambiguous
            or other[0].speaker_id is not None
        )
        first.speaker_id = first.display_name = first.identity_score = None
    return True


def _confirmed_claim(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    pair: list[_SpeechCandidate],
    other: list[_SpeechCandidate],
    index: int,
) -> bool:
    name = pair[index].speaker_id
    if name is None or other[index].speaker_id != name:
        return False
    prototype = next(v for row, v in profiles.profiles if row["id"] == name)
    supported = False
    for estimates in (pair, other):
        # Include the other track even if its own small runner-up margin
        # excluded it from the list of formal claims on this name.
        rival = engine._track_identity_embedding(estimates[1 - index])
        score = estimates[index].identity_score
        if (
            rival is None
            or score is None
            or score - float(prototype @ l2_normalize(rival))
            < engine._identity_config.match_margin
        ):
            return False
        if not supported:
            vote = _probe(engine, profiles, estimates[index])
            supported = vote is not None and vote.top == name and vote.supported
    return supported


def _improves_assignment(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    previous: list[_SpeechCandidate],
    anchor: _SpeechCandidate,
    pair: list[_SpeechCandidate],
) -> bool:
    names = {c.speaker_id for c in pair if c.speaker_id is not None}
    old_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    if not old_names <= names:
        return False
    moved = False
    for old in previous:
        if old.speaker_id is None:
            continue
        corr = (_matrix(pair, voice=False) @ _matrix([old], voice=False).T)[:, 0]
        best = int(np.argmax(corr))
        if pair[best].speaker_id == old.speaker_id:
            continue
        # Relocate a weak name only from the tracked anchor to the confirmed
        # remainder. Both separator runs must have preferred the latter.
        if (
            old is not anchor
            or best != 0
            or old.speaker_id != pair[1].speaker_id
            or pair[0].speaker_id is not None
        ):
            return False
        prior = _probe(engine, profiles, old)
        if prior is None or prior.supported:
            return False
        moved = True
    return len(previous) < 2 or old_names < names or moved


def recover_gallery_complement(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    native: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    if (
        len(native) < 2
        or not 1 <= len(previous) <= 2
        or (len(previous) == 2 and all(c.speaker_id for c in previous))
    ):
        return None
    alternate = None
    best = None
    best_rank = (0, -1.0)
    unresolved = []
    for old in previous:
        pair = _remainder_pair(engine, speech, old, native)
        if pair is None:
            continue
        if alternate is None:
            alternate = rate_masks(engine, speech, band, alternate=True)
            if len(alternate) < 2:
                return None
        other = _remainder_pair(engine, speech, old, alternate)
        if other is None:
            continue
        if len(previous) == 2:
            unresolved.append((pair, other))
        if not _name_pair(engine, profiles, pair, other):
            continue
        if not _improves_assignment(engine, profiles, previous, old, pair):
            continue
        residual = _checked_residual(engine, speech, previous, pair)
        if residual is None:
            continue
        rank = (
            sum(c.speaker_id is not None for c in pair),
            min(np.diag(_matrix(pair, voice=False) @ _matrix(other, voice=False).T)),
        )
        if rank > best_rank:
            best_rank = rank
            best = sorted(pair, key=lambda c: c.start), residual
    if best is not None:
        return best
    for pair, other in unresolved:
        matched = match_complement_tracks(engine, profiles, previous, pair, other)
        if matched is not None:
            residual = _checked_residual(engine, speech, previous, matched)
            if residual is not None:
                return sorted(matched, key=lambda c: c.start), residual
    return None


def _checked_residual(
    engine: _DecomposerContext,
    speech: np.ndarray,
    previous: list[_SpeechCandidate],
    pair: list[_SpeechCandidate],
) -> np.ndarray | None:
    residual = speech - pair[0].audio - pair[1].audio
    if np.linalg.norm(residual) > 0.18 * np.linalg.norm(speech):
        return None
    # The old, gated fragment can change gain within a syllable. Check
    # the same explained energy per track on its shorter time scale.
    if not all(
        _covers_existing(
            [track],
            pair,
            engine.sample_rate,
            align_to_clips=True,
            gain_window_seconds=0.1 if track.crosstalk_gated_seconds else 0.5,
        )
        for track in previous
    ):
        return None
    return residual
