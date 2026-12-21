"""Reassemble fragmented speakers only when every existing track has one owner."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .fragment_evidence import complementary, same_talker, single_voices
from .guide_coverage import accounted_speech
from .sung_evidence import correlation
from .types import _SpeechCandidate

ORIGIN = "mono:fragment_reassembly"


def owners(
    old: list[_SpeechCandidate], proposed: list[_SpeechCandidate]
) -> list[int] | None:
    if not 2 <= len(proposed) < len(old):
        return None
    result = []
    for g in old:
        affinity = [correlation(g.audio, c.audio) for c in proposed]
        i = int(np.argmax(affinity))
        rival = max(abs(v) for j, v in enumerate(affinity) if j != i)
        if (
            affinity[i] < 0.25
            or affinity[i] - rival < 0.15
            or (g.speaker_id is not None and g.speaker_id != proposed[i].speaker_id)
            or g.identity_ambiguous
            or proposed[i].identity_ambiguous
        ):
            return None
        result.append(i)
    known = [c.speaker_id for c in proposed if c.speaker_id is not None]
    if len(known) != len(set(known)) or len(set(result)) != len(proposed):
        return None
    return result


def reassemble(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    proposed: list[_SpeechCandidate],
    old_ratio: float,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    assignment = owners(old, proposed)
    if assignment is None:
        return None
    rate = engine.sample_rate
    signals = [c.audio for c in proposed]
    zero = np.zeros_like(x)
    norm = float(np.linalg.norm(x))
    rem = x - sum(signals, start=zero)
    if np.linalg.norm(rem) > min(0.20, old_ratio + 0.01) * norm:
        return None
    groups = [
        [g for k, g in zip(assignment, old, strict=True) if k == i]
        for i in range(len(proposed))
    ]
    tight = []
    for c, group in zip(proposed, groups, strict=True):
        pieces = [g.audio for g in group]
        if correlation(sum(pieces, start=zero), c.audio) < 0.88:
            return None
        exact = len(group) > 1 and complementary(pieces, c.audio, rate)
        if not exact and not accounted_speech(group, [c], zero, zero, rate):
            return None
        tight.append(exact)
    rivals = [engine._embedder.embed(normalize_level(s), rate) for s in signals]
    result = []
    for i in dict.fromkeys(assignment):
        c, group = proposed[i], groups[i]
        if len(group) > 1:
            if not same_talker(
                engine,
                [g.audio for g in group],
                c.audio,
                [r for j, r in enumerate(rivals) if i != j],
                tight[i],
            ):
                return None
        else:
            g = group[0]
            kept = rem + c.audio - g.audio
            if (
                g.speaker_id == c.speaker_id
                and correlation(g.audio, c.audio) > 0.955
                and all(
                    abs(correlation(g.audio, s)) < 0.13
                    for j, s in enumerate(signals)
                    if i != j
                )
                and np.linalg.norm(kept) <= min(0.12, old_ratio + 0.01) * norm
            ):
                c, rem = g, kept
        result.append(replace(c, origins=(*c.origins, ORIGIN)))
    if not single_voices(engine, [c.audio for c in result]):
        return None
    return result, rem
