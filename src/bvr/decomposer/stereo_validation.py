"""Waveform, speech and identity checks for a proposed stereo separation."""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .types import _SpeechCandidate


def _simultaneous(first: np.ndarray, second: np.ndarray, rate: int) -> bool:
    # Activity on opposite sides in successive turns may be one moving talker.
    # Require sustained independent waveforms at the same time within speech.
    size = max(1, round(0.04 * rate))
    stop = len(first) // size * size
    if not stop:
        return False
    a, b = (v[:stop].reshape(-1, size) for v in (first, second))
    ea, eb = (np.einsum("ij,ij->i", v, v) for v in (a, b))
    both = (ea > max(1e-9, 0.006 * ea.max())) & (eb > max(1e-9, 0.006 * eb.max()))
    both &= np.minimum(ea, eb) > 0.02 * np.maximum(ea, eb)
    both &= np.einsum("ij,ij->i", a, b) ** 2 < 0.35 * ea * eb
    return bool(
        np.count_nonzero(both) * size >= 0.32 * rate
        and np.any(both[:-2] & both[1:-1] & both[2:])
    )


def _guide_order(
    guides: list[_SpeechCandidate], recovered: list[_SpeechCandidate], rate: int
) -> list[int] | None:
    # Use samples across the old clips. A proposal must account for content
    # we already extracted, including a guide that previously mixed two voices.
    matched = []
    for guide in guides:
        active = np.flatnonzero(
            np.abs(guide.audio) > 0.001 * np.max(np.abs(guide.audio))
        )
        if not len(active):
            return None
        indices = active[:: max(1, int(np.ceil(len(active) / 64000)))]
        old = guide.audio[indices].astype(np.float64)
        proposals = np.column_stack([c.audio[indices] for c in recovered]).astype(
            np.float64
        )
        coeff, _, rank, _ = np.linalg.lstsq(proposals, old, rcond=None)
        error = old - proposals @ coeff
        if rank == 0 or error @ error > 0.25 * (old @ old):
            return None
        correlation = (old @ proposals) / np.maximum(
            1e-12, np.linalg.norm(old) * np.linalg.norm(proposals, axis=0)
        )
        best = int(np.argmax(correlation))
        if correlation[best] <= 0.0 or (
            len(guides) == 2
            and (
                correlation[best] < 0.65
                or correlation[best] - correlation[1 - best] < 0.20
            )
        ):
            return None
        support = (
            abs(proposals[:, best])
            if len(guides) == 2
            else np.max(abs(proposals), axis=1)
        )
        missing = old[support < 0.05 * abs(old)]
        if missing @ missing > 0.02 * (old @ old):
            return None
        # A camera/edit can swap the positions for just one phrase while
        # leaving whole-track correlation high. Preserve the existing mapping
        # when it positively identifies the other position in such a window.
        if len(guides) == 2 and _local_swap(guide.audio, recovered, best, rate):
            return None
        if (
            guide.speaker_id is not None
            and guide.speaker_id != recovered[best].speaker_id
        ):
            return None
        matched.append(best)
    if len(matched) == 1:
        matched.append(1 - matched[0])
    return matched if matched[0] != matched[1] else None


def _local_swap(
    guide: np.ndarray, recovered: list[_SpeechCandidate], best: int, rate: int
) -> bool:
    size = max(1, round(0.32 * rate))
    stop = len(guide) // size * size
    if not stop:
        return False
    g = guide[:stop].reshape(-1, size)
    energy = np.einsum("ij,ij->i", g, g)
    scores = []
    for c in recovered:
        v = c.audio[:stop].reshape(-1, size)
        denom = np.sqrt(energy * np.einsum("ij,ij->i", v, v))
        scores.append(np.einsum("ij,ij->i", v, g) / np.maximum(1e-12, denom))
    ours, rival = scores[best], scores[1 - best]
    return bool(
        np.any((energy > 0.01 * energy.max()) & (rival > 0.8) & (rival - ours > 0.25))
    )


def _speech_excerpts(
    engine: _DecomposerContext, c: _SpeechCandidate
) -> np.ndarray | None:
    assert engine._semantic is not None
    rate = engine.sample_rate
    active = np.concatenate(
        [c.audio[round(lo * rate) : round(hi * rate)] for lo, hi, _ in c.clips]
    )
    count = max(2, round(len(active) / (1.8 * rate)))
    if len(active) / count < 0.75 * rate:
        return None
    vectors = []
    for excerpt in np.array_split(active, count):
        norm = normalize_level(excerpt)
        assessment = engine._semantic.assess(norm, rate)
        if assessment.speech_probability < max(
            0.65, assessment.interference_probability + 0.10
        ):
            return None
        vectors.append(engine._embedder.embed(norm, rate))
    return np.stack(vectors)


def _distinct_voices(
    first: np.ndarray, second: np.ndarray, match: float, margin: float
) -> bool:
    for own, rival in ((first, second), (second, first)):
        # A window cannot validate itself. Each voice must match other speech
        # excerpts at its position, and not match the voice at the other one.
        rest = own.sum(axis=0) - own
        own_score = np.sum(own * rest, axis=1) / np.maximum(
            1e-12, np.linalg.norm(rest, axis=1)
        )
        other = rival.sum(axis=0)
        other_score = own @ other / max(1e-12, np.linalg.norm(other))
        if (
            np.any(own_score < match)
            or np.any(other_score >= match)
            or np.any(own_score - other_score < margin)
        ):
            return False
    return True


def _shared_residual(
    old: list[_SpeechCandidate], new: list[_SpeechCandidate], rate: int
) -> bool:
    """Veto adding the same background signal to two already extracted voices."""
    size = max(1, round(0.16 * rate))
    stop = len(old[0].audio) // size * size
    if not stop:
        return False
    a, b = (
        (n.audio[:stop] - o.audio[:stop]).reshape(-1, size)
        for o, n in zip(old, new, strict=True)
    )
    ea, eb = (np.einsum("ij,ij->i", v, v) for v in (a, b))
    cross = np.einsum("ij,ij->i", a, b)
    energy = ea + eb
    # Equal and opposite errors with no sum are a transfer, not background.
    suspect = (energy + 2 * cross > 0.20 * energy) & (
        np.minimum(ea, eb) > 0.04 * energy
    )
    suspect &= cross**2 > 0.80 * ea * eb
    speech_energy = sum(float(c.audio @ c.audio) for c in old)
    return bool(energy[suspect].sum() > max(1e-10, 0.001 * speech_energy))
