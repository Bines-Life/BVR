"""Resolve competing gallery claims on a pair observed at two input rates."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..config import EngineConfig
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_rate import _matrix
from .types import _SpeechCandidate


def _separated(scores: np.ndarray, floor: float, margin: float) -> bool:
    return bool(
        min(np.diag(scores)) >= max(floor, max(scores[0, 1], scores[1, 0]) + margin)
    )


def _claim(
    profiles: GallerySearchSnapshot,
    cfg: EngineConfig,
    vectors: np.ndarray,
    rankings: list[list[list[dict]]],
    index: int,
    reserved: str | None = None,
) -> dict | None:
    owner = rankings[0][index][0]
    name = owner["speaker_id"]
    if name == reserved:
        return None
    # The channel selected for export needs an ordinary, corroborated claim.
    # Only the comparison at the other rate may discount a verified peer.
    first = decide_match(rankings[0][index], cfg)
    if (
        first.status is not RecognitionStatus.IDENTIFIED
        or not profiles.supports_centered(
            vectors[0, index], name, first.threshold, cfg.match_margin
        )
    ):
        return None
    alternatives = [r for r in rankings[1][index] if r["speaker_id"] != reserved]
    if (
        alternatives[0]["speaker_id"] != name
        or decide_match(alternatives, cfg).status is not RecognitionStatus.IDENTIFIED
    ):
        return None
    proto = next(p for row, p in profiles.profiles if row["id"] == name)
    leads = (vectors[:, index] - vectors[:, 1 - index]) @ proto
    return owner if min(leads) >= cfg.match_margin else None


def _unsupported_name(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    old: _SpeechCandidate,
    witnesses: np.ndarray,
) -> bool:
    # A displaced old claim must also fail against the individual enrollment
    # samples on both acoustic estimates, independently of the new name.
    name = old.speaker_id
    vec = engine._track_identity_embedding(old)
    if name is None or vec is None:
        return False
    top = profiles.search(vec, top_k=1)[0]
    cfg = engine._identity_config
    if (
        top["speaker_id"] != name
        or top["threshold"] is not None
        or top["gallery_threshold"] is not None
        or profiles.supports_centered(vec, name, cfg.match_threshold, cfg.match_margin)
    ):
        return False
    for query in (vec, *witnesses):
        gap = profiles.enrollment_margin(query, name)
        if gap is None or gap >= cfg.match_margin:
            return False
    return True


def match_complement_tracks(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    previous: list[_SpeechCandidate],
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """Corroborate names only on distinct, repeatable pre-existing waveforms."""
    if len(previous) != 2 or len(profiles) < 3:
        return None
    cfg = engine._identity_config
    floor = float(np.sqrt(0.5))
    old_waves = _matrix(previous, voice=False)
    original, shifted = (_matrix(pair, voice=False) for pair in (native, alternate))
    order = np.argmax(original @ old_waves.T, axis=1)
    if order[0] == order[1] or not all(
        _separated(scores, floor, cfg.match_margin)
        for scores in (
            original @ shifted.T,
            original @ old_waves[order].T,
            shifted @ old_waves[order].T,
        )
    ):
        return None
    embeddings = []
    for group in (native, alternate):
        view = []
        for track in group:
            vector = engine._track_identity_embedding(track)
            if vector is None:
                return None
            view.append(l2_normalize(vector))
        embeddings.append(view)
    vectors = np.asarray(embeddings)
    raw = vectors[0] @ vectors[1].T
    centered = profiles.center_embeddings(vectors)
    if not _separated(raw, cfg.match_threshold, 0.0) or not _separated(
        centered[0] @ centered[1].T, cfg.match_threshold, cfg.match_margin
    ):
        return None
    # At most one name can already belong to a different channel. Keep two
    # other gallery competitors so that the usual runner-up margin still applies.
    rankings = [[profiles.search(v, top_k=3) for v in view] for view in vectors]
    old = [previous[i] for i in order]
    forward = _assign_pair(engine, profiles, old, native, vectors, rankings, raw)
    if forward is not None and all(c.speaker_id for c in forward):
        return forward
    reverse = _assign_pair(
        engine, profiles, old, alternate, vectors[::-1], rankings[::-1], raw.T
    )
    if forward is None:
        return reverse
    if reverse is not None and all(c.speaker_id for c in reverse):
        return reverse
    return forward


def _assign_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    previous: list[_SpeechCandidate],
    estimates: list[_SpeechCandidate],
    vectors: np.ndarray,
    rankings: list[list[list[dict]]],
    raw: np.ndarray,
) -> list[_SpeechCandidate] | None:
    cfg = engine._identity_config
    claims = [_claim(profiles, cfg, vectors, rankings, i) for i in (0, 1)]
    if claims.count(None) == 1:
        i = claims.index(None)
        peer = claims[1 - i]
        assert peer is not None
        claims[i] = _claim(profiles, cfg, vectors, rankings, i, peer["speaker_id"])
    if not any(
        c is not None and old.speaker_id is None
        for c, old in zip(claims, previous, strict=True)
    ):
        return None
    result = []
    for i, (claim, old) in enumerate(zip(claims, previous, strict=True)):
        name = claim["speaker_id"] if claim is not None else None
        if (
            old.speaker_id is not None
            and old.speaker_id != name
            and (
                name is not None
                or not _unsupported_name(engine, profiles, old, vectors[:, i])
            )
        ):
            return None
        if claim is None:
            rival = max(
                rankings[0][i][0]["score"],
                rankings[1][i][0]["score"],
                raw[0, 1],
                raw[1, 0],
            )
            if raw[i, i] < rival + cfg.match_margin:
                return None
        result.append(
            replace(
                estimates[i],
                speaker_id=name,
                display_name=claim["display_name"] if claim else None,
                identity_score=claim["score"] if claim else None,
                identity_model=cfg.embedding_model,
                identity_ambiguous=claim is None,
                origins=("sepformer:gallery_competing_pair",),
            )
        )
    return result
