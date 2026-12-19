"""Join locally verified dialogue images using their original guide slots."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..timeline import merge_intervals
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .program_speakers import guided_window
from .types import _SpeechCandidate


def guided_dialogue(
    engine: _DecomposerContext, x: np.ndarray, guides: list[_SpeechCandidate]
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    n = len(x)
    size = round(rate * _WINDOWED_SEPARATION_WINDOW_SECONDS)
    if n <= size:
        single = guided_window(engine, x, guides)
        return list(single.values()) if single else None
    # Local calls always include context. Blend the estimates themselves, never
    # the unstable blind slot indices returned by the model in adjacent windows.
    margin = round(0.5 * rate)
    fade = round(0.025 * rate)
    count = ceil(n / (size - 2 * margin))
    out: dict[int, _SpeechCandidate] = {}
    clips: dict[int, list[tuple[float, float]]] = {}
    for lo, hi in pairwise(np.linspace(0, n, count + 1).round().astype(int)):
        start = max(0, lo - margin)
        end = min(n, hi + margin)
        local = [replace(g, audio=g.audio[start:end]) for g in guides]
        block = guided_window(engine, x[start:end], local)
        if not block:
            return None
        first = max(0, lo - fade)
        last = min(n, hi + fade)
        weight = np.ones(last - first, dtype="float32")
        ramp = np.linspace(0.0, 1.0, 2 * fade, dtype="float32")
        if lo > 0:
            weight[: 2 * fade] = ramp
        if hi < n:
            weight[-2 * fade :] = 1 - ramp
        for k, c in block.items():
            if k not in out:
                out[k] = replace(c, audio=np.zeros_like(x))
                clips[k] = []
            saved = out[k]
            if (
                saved.speaker_id != c.speaker_id
                or saved.embedding @ c.embedding < engine._engine_config.match_threshold
            ):
                return None
            saved.audio[first:last] += weight * c.audio[first - start : last - start]
            clips[k].extend(
                (
                    max(first / rate, s + start / rate),
                    min(last / rate, e + start / rate),
                )
                for s, e, _ in c.clips
            )
    result = []
    for k, c in sorted(out.items()):
        spans = merge_intervals(clips[k])
        result.append(replace(c, clips=tuple((s, e, c.confidence) for s, e in spans)))
    return result
