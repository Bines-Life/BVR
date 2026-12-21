"""Test which physical source explains audio already assigned to a guide."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import pairwise

import numpy as np

from .types import _SpeechCandidate


def coverage(
    old: np.ndarray,
    speech: list[_SpeechCandidate],
    vocals: np.ndarray,
    music: np.ndarray,
    spans: Iterable[tuple[float, float]],
    rate: int,
    *,
    old_song: bool = False,
) -> bool:
    """Multiple verified voices may explain the same provisional turn slice.

    Fit on each phrase with bounded positive gains. Unclassified music vocals
    cannot substitute for an existing spoken voice. Conversely, correcting a
    song label requires evidence of *both* speech and a surviving music vocal.
    """
    voice_energy = song_energy = total = 0.0
    for start, end in spans:
        cuts = (
            np.linspace(
                round(start * rate),
                min(len(old), round(end * rate)),
                max(1, round((end - start) / 1.2)) + 1,
            )
            .round()
            .astype(int)
        )
        for lo, hi in pairwise(cuts):
            target = old[lo:hi].astype(float)
            power = float(target @ target)
            if power < 1e-8 or len(target) < 0.10 * rate:
                continue
            sources = np.column_stack(
                [*(c.audio[lo:hi] for c in speech), vocals[lo:hi], music[lo:hi]]
            ).astype(float)
            gains = np.clip(np.linalg.lstsq(sources, target, rcond=None)[0], 0.0, 1.8)
            v = sources[:, :-2] @ gains[:-2]
            s = sources[:, -2] * gains[-2]
            error = target - v - s - sources[:, -1] * gains[-1]
            if error @ error > 0.32 * power:
                return False
            if not old_song and (s @ s > 0.19 * power or v @ v < 0.40 * power):
                return False
            voice_energy += float(v @ v)
            song_energy += float(s @ s)
            total += power
    if total <= 1e-8:
        return False
    return not old_song or (voice_energy > 0.16 * total and song_energy > 0.015 * total)


def accounted_speech(
    guides: Iterable[_SpeechCandidate],
    tracks: list[_SpeechCandidate],
    vocals: np.ndarray,
    music: np.ndarray,
    rate: int,
) -> bool:
    for guide in guides:
        eligible = (
            tracks
            if guide.speaker_id is None
            else [c for c in tracks if c.speaker_id == guide.speaker_id]
        )
        if not eligible or (guide.speaker_id is not None and len(eligible) != 1):
            return False
        if not coverage(
            guide.audio,
            eligible,
            vocals,
            music,
            ((a, b) for a, b, _ in guide.clips),
            rate,
        ):
            return False
    return True
