"""Recover observed speech samples removed by a VAD crop, without filling its silent gaps."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .edge_prompts import supported_events
from .residual_witness import explains_mixture
from .role_context import speech_role
from .sung_evidence import correlation
from .types import _SpeechCandidate

ORIGIN = "sepformer:verified_crop_repair"
PROMPT_ORIGIN = "voxlock:short_event_confirmed"


def _repeatable(signal, views, index, lo, hi):
    z = signal[lo:hi]
    norm = np.linalg.norm(z)
    if norm < 1e-6:
        return False
    return all(
        correlation(z, v[index, lo:hi]) >= 0.86
        and 0.60 * norm <= np.linalg.norm(v[index, lo:hi]) <= 1.6 * norm
        for v in views
    )


def _gaps(z, clips, rate):
    # Energy nominates a region for testing; it cannot establish ownership.
    on = np.zeros(len(z), dtype=bool)
    for a, b in _frame_activity_intervals(
        z,
        rate,
        frame_ms=40,
        hop_ms=10,
        relative_floor_db=28,
        absolute_floor_dbfs=-52,
        min_duration_seconds=0.05,
        merge_gap_seconds=0.04,
    ):
        on[round(a * rate) : round(b * rate)] = True
    for a, b, _ in clips:
        on[round(a * rate) : round(b * rate)] = False
    edges = np.diff(np.r_[False, on, False].astype(int))
    return [
        (int(a), int(b))
        for a, b in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        if 0.05 * rate <= b - a <= 0.65 * rate
    ]


def propose_edges(
    engine: _DecomposerContext,
    mix: np.ndarray,
    sources: list[np.ndarray],
    parts: list[_SpeechCandidate],
    views: list[np.ndarray],
    *,
    contextual: bool = False,
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    n = len(mix)
    fade = round(engine.config.fade_ms * rate / 1000)
    if (
        len(parts) not in (2, 3)
        or len(views) < 3
        or engine.config.num_speakers != -1
        or engine._diarizer is None
        or engine._semantic is None
        or engine._music_first_state is not None
        or any(not c.clips for c in parts)
    ):
        return None
    residual = mix - sum((c.audio for c in parts), start=np.zeros_like(mix))
    signals = np.stack(sources)
    if np.linalg.norm(residual) < 0.025 * np.linalg.norm(mix):
        return None
    events = []
    affected = [
        (i, z, c)
        for i, (z, c) in enumerate(zip(sources, parts, strict=True))
        if np.linalg.norm(z - c.audio) >= 0.035 * np.linalg.norm(z)
    ]
    for i, z, c in affected:
        for lo, hi in _gaps(z, c.clips, rate):
            word = z[lo:hi]
            if (
                np.linalg.norm(word) < 0.045 * np.linalg.norm(z)
                or not _repeatable(z, views, i, lo, hi)
                or correlation(word, residual[lo:hi]) < 0.65
            ):
                continue
            events.append((i, lo, hi))
    confirmed = supported_events(engine, mix, signals, parts, events)
    result = list(parts)
    for i, z, c in affected:
        spans = [(a, b) for a, b, _ in c.clips]
        additions = [
            (lo / rate, hi / rate) for owner, lo, hi in confirmed if owner == i
        ]
        changed = bool(additions)
        spans.extend(additions)
        spans = merge_intervals(spans)
        audio = (
            _fade_regions(z, rate, spans, fade_ms=engine.config.fade_ms)
            if changed
            else c.audio.copy()
        )
        # Inside an existing verified speech interval, a recording boundary
        # isn't a transition to silence. Only undo the artificial ramp with
        # local cross-view support; leave fades at internal cuts intact.
        for a, b in spans:
            start, end = round(a * rate), round(b * rate)
            width = min(fade, (end - start) // 2)
            for lo, hi in (
                (0, width) if start == 0 else (0, 0),
                (n - width, n) if end == n else (0, 0),
            ):
                if hi <= lo:
                    continue
                loss = z[lo:hi] - audio[lo:hi]
                if np.linalg.norm(loss) > 0.025 * np.linalg.norm(z) and _repeatable(
                    z, views, i, max(0, lo - width), min(n, hi + width)
                ):
                    audio[lo:hi] = z[lo:hi]
                    changed = True
        if changed:
            result[i] = replace(
                c,
                audio=audio,
                clips=tuple((a, b, c.confidence) for a, b in spans),
                origins=(*c.origins, ORIGIN, PROMPT_ORIGIN)
                if additions
                else (*c.origins, ORIGIN),
            )
    if all(a is b for a, b in zip(parts, result, strict=True)):
        return None
    final = np.stack([c.audio for c in result])
    rem = mix - final.sum(0)
    if (
        np.linalg.norm(rem) > 0.9 * np.linalg.norm(residual)
        or not explains_mixture(mix, final, rate)
        or not all(speech_role(engine, s, contextual=contextual) for s in final)
    ):
        return None
    return result
