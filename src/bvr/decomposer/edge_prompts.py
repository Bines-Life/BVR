"""Challenge short candidate events with earlier/later prompts for every speaker."""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .sung_evidence import correlation
from .types import _SpeechCandidate

Event = tuple[int, int, int]  # source, first sample, end sample


def _event_response(sources, probe, event, speaker, scores) -> bool:
    owner, lo, hi = event
    local = sources[:, lo:hi]
    size = np.linalg.norm(local, axis=1)
    if size[owner] <= 1e-6:
        return False
    # Estimate a gain per audible source. A silent rival remains a negative
    # prompt but is not an ill-conditioned column in the regression.
    active = np.flatnonzero(size >= 0.08 * size[owner])
    design = local[active].T
    if np.linalg.cond(design / size[active]) > 10:
        return False
    i = int(np.flatnonzero(active == owner)[0])
    y = probe[lo:hi]
    gain = float(np.linalg.lstsq(design, y, rcond=None)[0][i])
    if speaker != owner:
        # A muted probe proves nothing about its selectivity. It must also
        # retrieve its own held-out voice more strongly than the proposed owner.
        return (
            scores[speaker] >= 0.50
            and scores[speaker] - scores[owner] >= 0.15
            and abs(gain) <= 0.35
        )
    return (
        scores[owner] >= 0.78
        and scores[owner] - max(s for j, s in enumerate(scores) if j != owner) >= 0.20
        and 0.55 <= gain <= 1.6
        and correlation(y, local[owner]) >= 0.85
    )


def supported_events(
    engine: _DecomposerContext,
    mix: np.ndarray,
    sources: np.ndarray,
    parts: list[_SpeechCandidate],
    events: list[Event],
) -> list[Event]:
    rate = engine.sample_rate
    extractor = engine._extractor
    if not events or extractor is None or not engine.config.enable_target_extraction:
        return []
    # Share each response across events. Exclude ALL nominated times (and a
    # guard on either side) from all prompts; the event cannot enroll itself.
    eligible = np.ones(len(mix), dtype=bool)
    margin = round(0.25 * rate)
    for _, lo, hi in events:
        eligible[max(0, lo - margin) : hi + margin] = False
    padded = np.pad(mix, (0, max(0, 4 * rate - len(mix))))
    passing = events.copy()
    for j, c in enumerate(parts):
        inside = np.zeros(len(mix), dtype=bool)
        for a, b, _ in c.clips:
            inside[max(0, round(a * rate)) : round(b * rate)] = True
        pos = np.flatnonzero(eligible & inside)
        if len(pos) < 1.2 * rate:
            return []
        first, second = np.array_split(pos, 2)
        for enroll, test in ((first, second), (second, first)):
            unit = np.pad(c.audio[enroll], (0, round(0.09 * rate)))
            cue = np.tile(unit, int(np.ceil(3.2 * rate / len(unit))))
            probe = extractor.extract(padded, reference=normalize_level(cue))[
                : len(mix)
            ]
            if len(probe) != len(mix) or not np.isfinite(probe).all():
                return []
            scores = [correlation(probe[test], z[test]) for z in sources]
            passing = [
                ev for ev in passing if _event_response(sources, probe, ev, j, scores)
            ]
            if not passing:
                return []
    return passing
