"""Retain quiet onsets next to a speech detection only with independent spatial support."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .types import _SpeechCandidate


def supported_edges(
    candidate: _SpeechCandidate,
    signal: np.ndarray,
    ears: np.ndarray,
    gains: np.ndarray,
    side_left: np.ndarray,
    pan: float,
    rate: int,
    fade_ms: float,
) -> _SpeechCandidate:
    width = max(1, round(0.02 * rate))

    def tiles(x):
        return np.pad(x, (0, -len(x) % width)).reshape(-1, width)

    ref = tiles(signal)
    power = (ref**2).sum(1)

    def agrees(image, scale):
        target = ref * scale
        obs = tiles(image)
        p = (target**2).sum(1)
        q = (obs**2).sum(1)
        return (
            ((target * obs).sum(1) > 0.80 * np.sqrt(p * q))
            & (q > 0.25 * p)
            & (q < 4 * p)
        )

    left, right = [agrees(ear, g) for ear, g in zip(ears, gains, strict=True)]
    spatial = agrees(side_left, pan) if abs(pan) >= 0.20 else np.zeros_like(left)
    loud = left if gains[0] > gains[1] else right
    supported = (
        loud
        & ((left & right) | spatial)
        & (power > max(width * 1e-6, power.max() * 10 ** (-45 / 10)))
    )
    near = np.zeros_like(supported)
    for a, b, _ in candidate.clips:
        near[
            max(0, int((a - 0.45) * rate / width)) : int(
                np.ceil((b + 0.45) * rate / width)
            )
        ] = True
    edges = np.diff(np.r_[False, supported & near, False].astype(int))
    spans = [(a, b) for a, b, _ in candidate.clips]
    for start, end in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
    ):
        if (end - start) * width >= 0.06 * rate:
            spans.append(
                (int(start) * width / rate, min(int(end) * width, len(signal)) / rate)
            )
    spans = merge_intervals(spans)
    return replace(
        candidate,
        audio=_fade_regions(signal, rate, spans, fade_ms=fade_ms),
        clips=tuple((a, b, candidate.confidence) for a, b in spans),
    )
