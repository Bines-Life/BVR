"""Carry independently discovered speaker slots across shared window context."""

from __future__ import annotations

from .sung_evidence import correlation
from .types import _SpeechCandidate


def match_overlap(
    previous: dict[int, _SpeechCandidate],
    current: list[_SpeechCandidate],
    offset: int,
    threshold: float,
) -> dict[int, _SpeechCandidate] | None:
    n = min(len(next(iter(previous.values())).audio) - offset, len(current[0].audio))
    if n <= 0:
        return None
    matched = {}
    unused = []
    for c in current:
        scores = []
        for k, p in previous.items():
            if c.speaker_id and p.speaker_id != c.speaker_id:
                continue
            a, b = p.audio[offset : offset + n], c.audio[:n]
            active = (
                min(
                    float(a @ a) / max(1e-12, float(p.audio @ p.audio)),
                    float(b @ b) / max(1e-12, float(c.audio @ c.audio)),
                )
                > 0.005
            )
            identity = float(p.embedding @ c.embedding)
            if identity < threshold:
                continue
            affinity = correlation(a, b) if active else 0.0
            if active and affinity < 0.70:
                continue
            if (
                not active
                and identity < max(0.62, threshold + 0.08)
                and not c.speaker_id
            ):
                continue
            scores.append((1 + affinity if active else identity, k))
        scores.sort(reverse=True)
        if not scores:
            unused.append(c)
            continue
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.12:
            return None
        k = scores[0][1]
        if k in matched:
            return None
        matched[k] = c
    # Open new slots only when the earlier voices remain uniquely accounted
    # for; an ambiguous return after silence must not grow the speaker count.
    if unused and set(matched) != set(previous):
        return None
    for j, c in enumerate(unused, max(previous) + 1):
        matched[j] = c
    return matched
