"""Shared evidence and rendering for independently verified fragment groups."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..timeline import merge_intervals
from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .fragment_evidence import complementary
from .remix_partition import partition
from .role_context import contextual_speech
from .shift_consensus import stable_observations
from .speech_projection import project_speech
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

ORIGIN = "mono:verified_fragment_remix"


@dataclass
class VerifiedGroups:
    pieces: list[list[_SpeechCandidate]]
    previous: np.ndarray
    sums: np.ndarray
    clips: list[list[tuple[float, float]]]
    narrow: np.ndarray
    wide: np.ndarray


def group_sources(
    engine: _DecomposerContext, mix, old, views, count
) -> VerifiedGroups | None:
    rate = engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    if (
        witness is None
        or not witness.available
        or rate != 16000
        or not count < len(old) <= 6
        or not 2 * rate <= len(mix) <= 8 * rate
        or engine.config.max_speakers < count
        or any(c.identity_ambiguous for c in old)
        or engine._diarizer is None
    ):
        return None
    if count == 2 and stable_observations(views, mix, 3, rate):
        return None
    options = stable_observations(views, mix, count, rate)
    if not options:
        return None
    tracks = np.stack([c.audio for c in old])
    images = []
    labels = None
    # Alternative stable partitions must not imply different owners. Average
    # only the first internally aligned set, not independent permutations.
    for j, option in enumerate(options):
        for observation in option:
            image = np.stack(project_speech(mix, list(observation), rate))
            vote = partition(tracks, image, count)
            if vote is None or (labels is not None and vote != labels):
                return None
            labels = vote
            if j == 0:
                images.append(image)
    raw = witness.separate(mix)
    if labels is None or raw is None or partition(tracks, raw, count) != labels:
        return None
    pieces = [
        [c for c, k in zip(old, labels, strict=True) if k == i] for i in range(count)
    ]
    sums = np.stack([np.sum([c.audio for c in g], axis=0) for g in pieces])
    spans = [
        merge_intervals([(a, b) for c in g for a, b, _ in c.clips])
        if len(g) > 1
        else []
        for g in pieces
    ]
    return VerifiedGroups(pieces, tracks, sums, spans, np.mean(images, axis=0), raw)


def checked_render(engine, mix, sources, signals, conserve=complementary):
    result = []
    for group, y, clips in zip(sources.pieces, signals, sources.clips, strict=True):
        if not (consistent_role(engine, y, "speech") or contextual_speech(engine, y)):
            return None
        if len(group) == 1:
            result.append(group[0])
            continue
        if not conserve([g.audio for g in group], y, engine.sample_rate):
            return None
        c = engine._analyze_candidate(y, ORIGIN)
        if c is None:
            return None
        engine._assign_known_identities([c])
        if c.identity_ambiguous or any(
            g.speaker_id and c.speaker_id != g.speaker_id for g in group
        ):
            return None
        # Only existing speech clips may be recombined. An intact singleton
        # retains its original samples, clip metadata and gallery identity.
        origins = tuple(dict.fromkeys(o for g in [*group, c] for o in g.origins))
        result.append(
            replace(
                c,
                audio=y,
                clips=tuple((a, b, c.confidence) for a, b in clips),
                origins=origins,
            )
        )
    known = [c.speaker_id for c in result if c.speaker_id]
    if len(known) != len(set(known)) or not confirms_activity(
        engine, mix, list(signals), result
    ):
        return None
    return result, mix - signals.sum(axis=0)
