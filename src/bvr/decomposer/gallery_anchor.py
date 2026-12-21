"""Remove a repeatable voice before assigning the residual channels together."""

from __future__ import annotations

import numpy as np

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_rate import PeelState, _matrix, rate_masks
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_anchor_group"
_WAVE_FLOOR = np.sqrt(0.5)


def _dominant(scores: np.ndarray, margin: float) -> int | None:
    index = int(np.argmax(scores))
    if (
        scores[index] < _WAVE_FLOOR
        or scores[index] - np.max(np.delete(scores, index), initial=-1.0) < margin
    ):
        return None
    return index


def _aligned_masks(
    engine: _DecomposerContext,
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
) -> list[tuple[_SpeechCandidate, _SpeechCandidate]]:
    if not native or not alternate:
        return []
    wave = _matrix(native, voice=False) @ _matrix(alternate, voice=False).T
    voice = _matrix(native, voice=True) @ _matrix(alternate, voice=True).T
    cfg = engine._engine_config
    pairs = []
    for i, row in enumerate(wave):
        j = _dominant(row, cfg.match_margin)
        if (
            j is not None
            and _dominant(wave[:, j], cfg.match_margin) == i
            and voice[i, j] >= cfg.match_threshold
        ):
            pairs.append((native[i], alternate[j]))
    return pairs


def _check_names(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    views: list[tuple[_SpeechCandidate, ...]],
    tracks: list[_SpeechCandidate],
    earlier: dict[str, np.ndarray],
    anchor_owner: str | None,
) -> bool:
    engine._assign_known_identities(tracks, snapshot=profiles)
    if any(t.speaker_id != name for t, name in zip(tracks, earlier)):
        return False
    anchor = len(earlier)
    names = [c.speaker_id for c in tracks]
    if (
        names.count(None) > 1
        or (anchor_owner is None and None in names[anchor + 1 :])
        or (anchor_owner is not None and names[anchor] != anchor_owner)
        or len(set(names) - {None}) < 3
    ):
        return False
    cfg = engine._identity_config
    vectors = []
    for group in views:
        group_vectors = []
        for item in group:
            vector = engine._track_identity_embedding(item)
            if vector is None:
                return False
            group_vectors.append(l2_normalize(vector))
        vectors.append(
            np.broadcast_to(np.stack(group_vectors), (3, profiles.embedding_dim))
        )
    all_vec = np.stack(vectors)
    owners = {row["id"]: proto for row, proto in profiles.profiles}
    for i, name in enumerate(names):
        samples = all_vec[i]
        if name is None:
            # The repeatability of the anonymous speaker must exceed both
            # their best enrolled match and their resemblance to any other track.
            rival = float(np.max(samples @ np.delete(all_vec[:, -1], i, axis=0).T))
            for vec in samples:
                ranked = profiles.search(vec, top_k=2)
                if (
                    decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
                    and ranked[0]["speaker_id"] not in names
                ):
                    return False
                rival = max(rival, ranked[0]["score"])
            if np.min(samples @ samples.T) < max(
                cfg.match_threshold, rival + cfg.match_margin
            ):
                return False
            tracks[i].identity_ambiguous = True
            continue
        # All three estimates must prefer this actual waveform over the
        # competitors. Use their mean lead as well as its sign in each view.
        scores = all_vec @ owners[name]
        gap = scores[i] - np.max(np.delete(scores, i, axis=0), axis=0)
        if min(gap) < 0 or np.mean(gap) < cfg.match_margin:
            return False
        if i < anchor:
            continue  # The preceding recursive step already checked both rates.
        centered = False
        for vec in samples:
            ranked = profiles.search(vec, top_k=2)
            decision = decide_match(ranked, cfg)
            if (
                ranked[0]["speaker_id"] != name
                or decision.status is not RecognitionStatus.IDENTIFIED
            ):
                return False
            centered |= profiles.supports_centered(
                vec, name, decision.threshold, cfg.match_margin
            )
        if not centered:
            gaps = [profiles.enrollment_margin(vec, name) for vec in samples]
            examples = [gap is not None and gap >= cfg.match_margin for gap in gaps]
            if not examples[-1] or not any(examples[:2]):
                return False
    return True


def _survives_another_removal(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: list[_SpeechCandidate],
    peer_views: list[tuple[_SpeechCandidate, ...]],
    residual: np.ndarray,
    band: np.ndarray,
) -> bool:
    """Remove the known peer most audible in the anonymous track and check it again."""
    guest = next(track for _, _, track in peer_views if track.speaker_id is None)
    guest_wave = l2_normalize(guest.audio)
    native, shifted, _ = max(
        (view for view in peer_views if view[-1].speaker_id is not None),
        key=lambda view: abs(l2_normalize(view[-1].audio) @ guest_wave),
    )
    # Subtract the acoustic estimate used in this peel. The additional VAD
    # and fades on the export can leave part of the peer in this diagnostic.
    rest = residual - (native.audio + shifted.audio) * 0.5
    cfg = engine._identity_config
    reference = engine._track_identity_embedding(guest)
    if reference is None:
        return False
    reference = l2_normalize(reference)
    names = {c.speaker_id for c in tracks}
    for alternate in (False, True):
        estimates = rate_masks(engine, rest, band, alternate=alternate)
        if not estimates:
            return False
        match = _dominant(
            _matrix(estimates, voice=False) @ guest_wave,
            cfg.match_margin,
        )
        if match is None:
            return False
        vector = engine._track_identity_embedding(estimates[match])
        if vector is None:
            return False
        ranked = profiles.search(vector, top_k=2)
        if (
            decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
            and ranked[0]["speaker_id"] not in names
        ):
            return False
        if reference @ l2_normalize(vector) < max(
            cfg.match_threshold, ranked[0]["score"] + cfg.match_margin
        ):
            return False
    return True


def _finish_group(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    state: PeelState,
    pairs: list[tuple[_SpeechCandidate, _SpeechCandidate]],
    previous: list[_SpeechCandidate],
    speech: np.ndarray,
    old_anchor: _SpeechCandidate,
    after_anchor: np.ndarray,
    band: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    tracks = []
    views: list[tuple[_SpeechCandidate, ...]] = []
    for audio in state.sources.values():
        track = _analyze_local_track(engine, audio, _ORIGIN)
        if track is None:
            return None
        tracks.append(track)
        views.append((track,))
    for a, b in pairs:
        track = _analyze_local_track(engine, (a.audio + b.audio) * 0.5, _ORIGIN)
        if track is None:
            return None
        tracks.append(track)
        views.append((a, b, track))
    residual = speech - np.sum([t.audio for t in tracks], axis=0)
    if np.linalg.norm(residual) > 0.18 * np.linalg.norm(speech) or not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=True
    ):
        return None
    if not _check_names(
        engine, profiles, views, tracks, state.sources, old_anchor.speaker_id
    ):
        return None
    names = [c.speaker_id for c in tracks]
    waves = _matrix(tracks, voice=False)
    for old in previous:
        if old.speaker_id is None:
            continue
        if old.speaker_id not in names:
            return None
        corr = np.abs(waves @ l2_normalize(old.audio))
        best = _dominant(corr, engine._identity_config.match_margin)
        if (best is None and old_anchor.speaker_id is not None) or (
            best is not None and names[best] != old.speaker_id
        ):
            return None
    if old_anchor.speaker_id is not None and None in names:
        # Without a previous anonymous track to anchor it, the extra voice
        # must exceed the residual budget and survive an independent subtraction.
        guest = tracks[names.index(None)]
        if np.linalg.norm(guest.audio) <= 0.18 * np.linalg.norm(speech):
            return None
        if not _survives_another_removal(
            engine,
            profiles,
            tracks,
            views[len(state.sources) + 1 :],
            after_anchor,
            band,
        ):
            return None
    return sorted(tracks, key=lambda c: c.start), residual


def recover_anchored_group(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    states: list[PeelState],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    limit: int,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    margin = engine._engine_config.match_margin
    # Three identified masks can still share audio from a fourth speaker.
    known_roster = len(previous) >= 3 and all(c.speaker_id for c in previous)
    for state in states:
        pairs = _aligned_masks(engine, state.native, state.alternate)
        if not pairs or len(state.sources) + 3 > limit:
            continue
        native, alternate = (
            _matrix(group, voice=False) for group in (state.native, state.alternate)
        )
        tried: set[int] = set()
        for old in previous:
            if old.speaker_id is not None and not known_roster:
                continue
            vector = _matrix([old], voice=False)[0]
            i, j = (
                _dominant(native @ vector, margin),
                _dominant(alternate @ vector, margin),
            )
            if i is None or j is None or i in tried:
                continue
            anchor = (state.native[i], state.alternate[j])
            if not any(a is anchor[0] and b is anchor[1] for a, b in pairs):
                continue
            tried.add(i)
            rest = state.residual - (anchor[0].audio + anchor[1].audio) * 0.5
            left = rate_masks(engine, rest, band, alternate=False)
            count = len(state.sources) + 1 + len(left)
            if (
                len(left) < 2
                or count <= max(3, len(previous))
                or count > limit
                or (engine.config.num_speakers > 0 and count != limit)
            ):
                continue
            right = rate_masks(engine, rest, band, alternate=True)
            if len(right) != len(left):
                continue
            aligned = _aligned_masks(engine, left, right)
            if len(aligned) == len(left) and (
                not known_roster or count == len(previous) + 1
            ):
                result = _finish_group(
                    engine,
                    profiles,
                    state,
                    [anchor, *aligned],
                    previous,
                    speech,
                    old,
                    rest,
                    band,
                )
                if result is not None:
                    return result
    return None
