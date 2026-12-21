"""Physical checks for replacing mixed dialogue while preserving an existing music bed."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .shift_consensus import disputed_tiles, stable_groups
from .speech_projection import project_speech
from .types import _SpeechCandidate


def _power(z: np.ndarray, rate: int, seconds: float = 0.32) -> np.ndarray:
    width = max(1, round(seconds * rate))
    return (np.pad(z, (0, -len(z) % width)).reshape(-1, width) ** 2).sum(1)


def weak_bed(mix: np.ndarray, bed: np.ndarray, rate: int) -> bool:
    # Bound brief cues as well as the average. In quiet frames the same
    # program-relative noise floor avoids treating separator tails as music.
    if not len(mix) or len(bed) != len(mix):
        return False
    p, q = _power(mix, rate), _power(bed, rate)
    return bool(
        p.sum() > 1e-9
        and q.sum() <= 0.10**2 * p.sum()
        and np.all(q <= np.maximum(0.22**2 * p, 0.10**2 * p.mean()))
    )


def missing_activity(
    guides: list[_SpeechCandidate], parts: list[_SpeechCandidate], rate: int
) -> bool:
    # A fixed speaker count can be right even when two turn slices both contain
    # the same simultaneous talkers. Require positive evidence of undercoverage.
    def count(group):
        p = np.stack([_power(t.audio, rate, 0.04) for t in group])
        return (p > np.maximum(1e-10, 0.015 * p.max(axis=1, keepdims=True))).sum(0)

    actual = count(parts)
    previous = count(guides)
    disputed = (actual >= 2) & (previous < actual)
    width = max(1, round(0.04 * rate))
    padding = -len(parts[0].audio) % width
    samples = int(disputed.sum()) * width - int(disputed[-1]) * padding
    return samples >= 0.32 * rate


def matches_observation(
    mix: np.ndarray, tracks: list[_SpeechCandidate], views: list[np.ndarray], rate: int
) -> bool:
    wave = np.stack([c.audio for c in tracks])
    return any(
        speaker_order(wave, np.stack(project_speech(mix, list(group), rate)), rate)
        is not None
        for group in stable_groups(views, mix, len(tracks), rate)
    )


def speaker_order(
    wave: np.ndarray, other: np.ndarray, rate: int
) -> tuple[int, ...] | None:
    # One assignment for every phrase: changing speakers midway is a veto.
    if wave.shape != other.shape or len(wave) < 2:
        return None
    den = np.outer(np.linalg.norm(wave, axis=1), np.linalg.norm(other, axis=1))
    aff = (wave @ other.T) / np.maximum(1e-12, den)
    for seq in permutations(range(len(wave))):
        match = aff[:, list(seq)]
        if (
            np.min(np.diag(match)) >= 0.92
            and np.max(abs(match[~np.eye(len(wave), dtype=bool)])) <= 0.20
            and not np.any(disputed_tiles(wave, other[list(seq)], rate))
        ):
            return seq
    return None


def quiet_mask(source: np.ndarray, rendered: np.ndarray, rate: int) -> bool:
    """A speech decision may survive trimming noise, never removal of a phrase."""
    signal = _power(source, rate, 0.04)
    removed = _power(source - rendered, rate, 0.04)
    return bool(
        signal.sum() > 1e-9
        and removed.sum() <= 0.05**2 * signal.sum()
        and np.all(removed <= np.maximum(0.15**2 * signal, 0.03**2 * signal.max()))
    )


def side_explained(
    side: np.ndarray, tracks: list[_SpeechCandidate], mix: np.ndarray, rate: int
) -> bool:
    # A cancelled, wide music bed can be inaudible in the downmix. When there
    # is appreciable side energy, the speech images must explain it locally.
    if len(side) != len(mix):
        return False
    if weak_bed(mix, side, rate):
        return True
    signals = np.stack([c.audio for c in tracks], axis=1)
    step = max(1, round(0.5 * rate))
    floor = 1e-8 + 0.001 * np.mean(mix**2)
    for i in range(0, len(side), step):
        x = signals[i : i + step]
        y = side[i : i + step]
        p = float(y @ y)
        m = mix[i : i + step]
        scale = max(float(m @ m), len(m) * floor)
        if p < 0.05**2 * scale:
            continue
        fit = np.linalg.lstsq(x, y, rcond=None)[0].clip(-1.2, 1.2)
        rem = y - x @ fit
        if rem @ rem > 0.15**2 * p + 0.04**2 * scale:
            return False
    return True
