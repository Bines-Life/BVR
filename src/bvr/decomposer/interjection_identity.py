"""Veto a short sung-bus transfer when the proposed voice contradicts its owner."""

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .short_turn_identity import _preference
from .soundtrack_word_identity import _reference


def distinct_from_reader(engine, word, reader):
    """Two disjoint references must distinguish the candidate in both directions."""
    rate = engine.sample_rate
    if (
        engine._extractor is None
        or not 0.10 * rate <= len(word) <= 0.8 * rate
        or len(reader) < 2 * max(len(word), 0.8 * rate)
    ):
        return False
    halves = np.array_split(reader, 2)
    embed = lambda z: engine._embedder.embed(normalize_level(z), rate)
    query = embed(word)
    for anchor, held in (halves, halves[::-1]):
        v = embed(anchor)
        # Short syllables often score poorly even against their own reader. Compare
        # against similarly short samples of the other half, never the anchor itself.
        starts = np.unique(np.linspace(0, len(held) - len(word), 9, dtype=int))
        clips = [held[k : k + len(word)] for k in starts]
        levels = np.array([np.linalg.norm(z) for z in clips])
        scores = [
            float(v @ embed(z))
            for z, level in zip(clips, levels, strict=True)
            if level > max(1e-7, 0.22 * levels.max())
        ]
        if len(scores) < 3:
            return False
        margin = engine.config.extraction_consistency_margin
        if float(v @ query) + margin >= np.quantile(scores, 0.15):
            return False

    # Put the *actual proposed output* beside an independently recorded phrase.
    # A held-out prompt must choose the reader, and the word must choose differently,
    # even after exchanging the reader halves and changing the level and alignment.
    q = _reference(word, rate)
    for anchor, held, shift, gain in (
        (*halves, 0.19, 1.05),
        (*reversed(halves), 0.43, 0.95),
    ):
        a = _reference(anchor, rate)
        b = np.roll(q, round(shift * rate)) * gain
        mix = a + b

        match = min(
            _preference(engine, prompt, mix, a, b)
            for prompt in (a, _reference(held, rate))
        )
        if match < 0.35:
            return False
        candidate = _preference(engine, q, mix, a, b)
        if candidate >= 0 or match - candidate < 0.45:
            return False
    return True


def keep_reader_bursts(engine, wave, spans, references):
    """Remove only contradictory bursts from a proposed (not yet committed) transfer."""
    rate = engine.sample_rate
    kept = []
    for a, b in spans:
        sl = slice(round(a * rate), round(b * rate))
        try:
            different = references and all(
                distinct_from_reader(engine, wave[sl], ref) for ref in references
            )
        except (BvrError, RuntimeError, ValueError, OSError):
            different = False  # A missing check does not contradict the earlier evidence.
        if different:
            wave[sl] = 0
        else:
            kept.append((a, b))
    return kept
