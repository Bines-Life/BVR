"""Cross-check short speaker masks and their gallery claims at two input rates."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_overlap import _calibrated_masks
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_rate_pair"


def pair_masks(
    engine: _DecomposerContext, speech: np.ndarray, band: np.ndarray, *, alternate: bool
) -> list[_SpeechCandidate]:
    model_input = resample_poly(speech, 5, 4) if alternate else speech
    masks = _calibrated_masks(engine, model_input, band)
    if alternate:
        masks = resample_poly(masks, 4, 5, axis=1)[:, : len(speech)]
    level = 0.075 * np.linalg.norm(speech)
    tracks = []
    for mask in masks:
        if np.linalg.norm(mask) > level:
            c = _analyze_local_track(
                engine, mask, _ORIGIN if alternate else "sepformer:gallery_pair"
            )
            if c is not None:
                tracks.append(c)
    return tracks


def _matrix(tracks: list[_SpeechCandidate], *, voice: bool) -> np.ndarray:
    rows = np.stack([c.embedding if voice else c.audio for c in tracks])
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class _Match:
    top: str
    status: RecognitionStatus
    supported: bool


class _Cohort:
    def __init__(self, profiles: GallerySearchSnapshot) -> None:
        self.profiles = profiles
        self.names = [row["id"] for row, _ in profiles.profiles]
        self.prototypes = np.stack([vector for _, vector in profiles.profiles])
        self.mean = self.prototypes.mean(axis=0)
        centered = self.prototypes - self.mean
        self.centered = centered / np.maximum(
            np.linalg.norm(centered, axis=1, keepdims=True), 1e-12
        )

    def probe(self, engine: _DecomposerContext, c: _SpeechCandidate) -> _Match | None:
        """Test the raw gallery winner in both the original and centered spaces."""
        vector = engine._track_identity_embedding(c)
        if vector is None:
            return None
        cfg = engine._identity_config
        ranked = self.profiles.search(vector, top_k=2)
        decision = decide_match(ranked, cfg)
        owner = ranked[0]["speaker_id"]
        if decision.status is not RecognitionStatus.IDENTIFIED:
            return _Match(owner, decision.status, False)
        if len(self.names) <= 2:
            return _Match(owner, decision.status, True)
        query = l2_normalize(vector)
        delta = query - self.mean
        # Shared channel and corpus characteristics can inflate the cosine to
        # every prototype. The raw score remains the reported gallery score.
        fused = (
            self.prototypes @ query
            + self.centered @ delta / max(float(np.linalg.norm(delta)), 1e-12)
        ) / 2
        i = self.names.index(owner)
        supported = (
            fused[i] >= decision.threshold
            and fused[i] - np.max(np.delete(fused, i)) >= cfg.match_margin
        )
        return _Match(owner, decision.status, bool(supported))


def recover_rate_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    *,
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    alternative = pair_masks(engine, speech, band, alternate=True)
    if len(alternative) != 2:
        return None
    wave = _matrix(stems, voice=False) @ _matrix(alternative, voice=False).T
    order = np.argmax(wave, axis=1)
    if order[0] == order[1]:
        return None
    alternative = [alternative[i] for i in order]
    margin = engine._engine_config.match_margin
    for scores, minimum in (
        (wave[:, order], np.sqrt(0.5)),
        (
            _matrix(stems, voice=True) @ _matrix(alternative, voice=True).T,
            engine._engine_config.match_threshold,
        ),
    ):
        same = np.diag(scores)
        if min(same) < minimum or min(same) - max(scores[0, 1], scores[1, 0]) < margin:
            return None
    cohort = _Cohort(profiles)
    tracks = [replace(c, origins=(_ORIGIN,)) for c in stems]
    engine._assign_known_identities(tracks, snapshot=profiles)
    probes = []
    for track, other in zip(tracks, alternative, strict=True):
        first = cohort.probe(engine, track)
        second = cohort.probe(engine, other)
        if first is None or second is None or track.identity_model is None:
            return None
        probes.append((first, second))
        if (
            first.top == second.top == track.speaker_id
            and first.status is second.status is RecognitionStatus.IDENTIFIED
            and (first.supported or second.supported)
        ):
            continue
        track.speaker_id = track.display_name = None
        track.identity_score = None
        track.identity_ambiguous = any(
            p.status is not RecognitionStatus.UNKNOWN for p in (first, second)
        )
    names = {c.speaker_id for c in tracks if c.speaker_id is not None}
    old_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    if not names or (len(previous) >= 2 and not old_names < names):
        return None
    if old_names - names:
        # Retire a single unsupported claim only when its waveform follows
        # the independently recovered anonymous speaker in both estimates.
        if len(previous) != 1 or len(names) != 1 or len(profiles) <= 2:
            return None
        source = previous[0]
        prior = cohort.probe(engine, source)
        if prior is None or (prior.top == source.speaker_id and prior.supported):
            return None
        unknown = next(i for i, c in enumerate(tracks) if c.speaker_id is None)
        if any(p.top == source.speaker_id for p in probes[unknown]):
            return None
        for estimates in (stems, alternative):
            corr = (_matrix([source], voice=False) @ _matrix(estimates, voice=False).T)[
                0
            ]
            if corr[unknown] < max(np.sqrt(0.5), corr[1 - unknown] + margin):
                return None
    residual = speech - tracks[0].audio - tracks[1].audio
    if np.linalg.norm(residual) > 0.42 * np.linalg.norm(speech) or not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=allow_turn_merges
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual
