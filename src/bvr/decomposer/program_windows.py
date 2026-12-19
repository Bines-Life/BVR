"""Join locally verified dialogue images across windows without assuming blind slot order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..timeline import merge_intervals
from .consensus_alignment import match_overlap
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .independent_speech import independent_window
from .program_speakers import guided_window
from .types import _SpeechCandidate


def guided_dialogue(
    engine: _DecomposerContext, x: np.ndarray, guides: list[_SpeechCandidate]
) -> list[_SpeechCandidate] | None:
    return _join(engine, x, guides)


def independent_dialogue(
    engine: _DecomposerContext,
    x: np.ndarray,
    *,
    minimum: int = 1,
    allow_pair: bool = False,
) -> list[_SpeechCandidate] | None:
    stems = _join(engine, x, None)
    if stems is not None and len(stems) >= minimum:
        return stems
    # A shorter speaker can fall almost entirely on a boundary. On short
    # recordings retry with full context on both sides. Keep the first verified
    # mapping when it succeeds and avoid a second traversal of long recordings.
    size = round(engine.sample_rate * _WINDOWED_SEPARATION_WINDOW_SECONDS)
    if size < len(x) <= 2 * size:
        other = _join(engine, x, None, full_context=True)
        if other is not None and (
            len(other) >= minimum
            or (allow_pair and len(other) >= 2 and len(stems or []) < 2)
        ):
            return other
    return stems if allow_pair and stems is not None and len(stems) >= 2 else None


def checked_windows(
    engine, x, separate: Callable[[int, int], list[_SpeechCandidate] | None]
):
    """Join signals checked on two aligned inputs using the existing overlap assignment."""
    return _join(engine, x, None, separate=separate)


def _join(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate] | None,
    *,
    full_context: bool = False,
    separate: Callable[[int, int], list[_SpeechCandidate] | None] | None = None,
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    n = len(x)
    size = round(rate * _WINDOWED_SEPARATION_WINDOW_SECONDS)
    if n <= size:
        if guides is None:
            return separate(0, n) if separate else independent_window(engine, x)
        single = guided_window(engine, x, guides)
        return list(single.values()) if single else None
    # Local calls always include context. Blend the estimates themselves, never
    # the unstable blind slot indices returned by the model in adjacent windows.
    margin = round(0.5 * rate)
    fade = round(0.025 * rate)
    count = ceil(n / (size - 2 * margin))
    out: dict[int, _SpeechCandidate] = {}
    clips: dict[int, list[tuple[float, float]]] = {}
    prev: dict[int, _SpeechCandidate] = {}
    prev_start = 0
    for lo, hi in pairwise(np.linspace(0, n, count + 1).round().astype(int)):
        start = max(0, lo - margin)
        end = min(n, hi + margin)
        if guides is None:
            if full_context:
                start = min(max(0, (lo + hi - size) // 2), n - size)
                end = start + size
            independent = (
                separate(start, end)
                if separate
                else independent_window(engine, x[start:end])
            )
            if not independent:
                return None
            block = (
                match_overlap(
                    prev,
                    independent,
                    start - prev_start,
                    engine._engine_config.match_threshold,
                )
                if prev
                else dict(enumerate(independent))
            )
            if block is not None:
                if set(block) - set(prev) and set(out) != set(prev):
                    return None
                prev, prev_start = block, start
        else:
            local = [replace(g, audio=g.audio[start:end]) for g in guides]
            block = guided_window(engine, x[start:end], local)
        if not block or (
            guides is None and len(set(out) | set(block)) > engine.config.max_speakers
        ):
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
            if c.origins != saved.origins:
                saved = out[k] = replace(
                    saved, origins=tuple(dict.fromkeys((*saved.origins, *c.origins)))
                )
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
        if (
            guides is None
            and sum(e - s for s, e in spans) < engine.config.min_speaker_track_seconds
        ):
            return None
        result.append(replace(c, clips=tuple((s, e, c.confidence) for s, e in spans)))
    return result
