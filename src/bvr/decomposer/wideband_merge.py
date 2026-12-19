"""Split a verified mixed guide without rewriting the already isolated other speaker."""

from __future__ import annotations

import numpy as np

from .context import _DecomposerContext
from .residual_windows import contains_two_voices
from .sung_evidence import correlation
from .types import _SpeechCandidate
from .wideband_dialogue import verified_render, wideband_dialogue


def _owners(
    anchor: _SpeechCandidate,
    mixed: _SpeechCandidate,
    candidates: list[_SpeechCandidate],
    rate: int,
) -> list[int] | None:
    scores = [correlation(anchor.audio, c.audio) for c in candidates]
    i = int(np.argmax(scores))
    remaining = [j for j in range(3) if j != i]
    if (
        scores[i] < 0.94
        or any(abs(scores[j]) > 0.18 for j in remaining)
        or anchor.speaker_id != candidates[i].speaker_id
        or np.linalg.norm(anchor.audio - candidates[i].audio)
        > 0.35 * np.linalg.norm(anchor.audio)
    ):
        return None
    # The mixed guide must carry both remaining voices, not just correlate
    # with one of them. Use one nonnegative fit for the whole recording;
    # changing gains in each tile could conceal a lost or swapped phrase.
    matrix = np.column_stack([candidates[j].audio for j in remaining]).astype(float)
    gains, _, rank, _ = np.linalg.lstsq(matrix, mixed.audio, rcond=None)
    if rank != 2 or np.any(gains < 0.35) or np.any(gains > 1.8):
        return None
    explained = matrix * gains
    norm = np.linalg.norm(mixed.audio)
    if norm == 0 or np.min(np.linalg.norm(explained, axis=0)) < 0.18 * norm:
        return None
    error = mixed.audio - explained.sum(axis=1)
    if np.linalg.norm(error) > 0.35 * norm:
        return None
    # No existing substantial phrase may disappear during the split.
    width = round(0.32 * rate)
    for lo in range(0, len(error), width):
        target = np.linalg.norm(mixed.audio[lo : lo + width])
        if (
            target > 0.08 * norm
            and np.linalg.norm(error[lo : lo + width]) > 0.57 * target
        ):
            return None
    return sorted(
        remaining, key=lambda j: -correlation(mixed.audio, candidates[j].audio)
    )


def _loses_phrase(change: np.ndarray, sources: list[np.ndarray], rate: int) -> bool:
    """Does the added residual take a coherent part of an independently heard voice?"""
    width = round(0.32 * rate)
    for source in sources:
        starts = range(0, len(source), max(1, width // 2))
        frames = [source[i : i + width] for i in starts]
        powers = [float(y @ y) for y in frames]
        floor = max(1e-10, 0.02 * max(powers))
        for i, y, power in zip(starts, frames, powers, strict=True):
            # Check whether this phrase lost amplitude. Residual loudness
            # alone cannot distinguish that from unrelated background.
            if power >= floor and abs(change[i : i + len(y)] @ y) > 0.10 * power:
                return True
    return False


def split_verified_pair(
    engine: _DecomposerContext,
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    cfg, rate = engine.config, engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    if (
        witness is None
        or not witness.available
        or len(guides) != 2
        or not 2 * rate <= len(mix) <= 8 * rate
        or cfg.num_speakers != -1
        or cfg.max_speakers < 3
        or engine._music_first_state is not None
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
    ):
        return None
    mixed = [i for i, c in enumerate(guides) if contains_two_voices(engine, [c])]
    if len(mixed) != 1:
        return None
    m = mixed[0]
    # Do not guess which of two people owns an existing gallery ID.
    if guides[m].speaker_id is not None:
        return None
    candidates = wideband_dialogue(engine, mix, guides, None)
    if not candidates:
        return None
    owned = _owners(guides[1 - m], guides[m], candidates, rate)
    if owned is None:
        return None
    result = list(guides)
    result[m] = candidates[owned[0]]
    result.append(candidates[owned[1]])
    rem = mix - sum((c.audio for c in result), start=np.zeros_like(mix))
    if np.linalg.norm(rem) > 0.18 * np.linalg.norm(mix) or _loses_phrase(
        rem - residual, [c.audio for c in candidates], rate
    ):
        return None
    return (result, rem) if verified_render(engine, mix, result, guides) else None
