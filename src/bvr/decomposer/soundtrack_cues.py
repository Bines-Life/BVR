"""Use a disjoint spoken turn as a prompt; never enroll from the disputed audio."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from ..timeline import merge_intervals
from .context import _DecomposerContext
from .soundtrack_gaps import overlap
from .sung_evidence import correlation, scores
from .types import _SpeechCandidate


@dataclass(frozen=True)
class Cue:
    owner: int
    lo: int
    hi: int
    prompt: np.ndarray
    vector: np.ndarray


def anchored_cues(group, speaker, cues, rate):
    """Use only the audio actually embedded for each independent cue."""
    return [
        c
        for c in cues
        if sum(
            overlap(c.lo / rate, min(c.hi / rate, c.lo / rate + 5), z.start, z.end)
            for z in group
            if z.speaker == speaker
        )
        >= 0.5 * min(5, (c.hi - c.lo) / rate)
    ]


def spoken_cues(
    engine: _DecomposerContext, tracks: list[_SpeechCandidate]
) -> list[Cue]:
    rate = engine.sample_rate
    result = []
    for i, track in enumerate(tracks):
        for start, end, _ in sorted(track.clips, key=lambda c: c[0] - c[1]):
            if end - start < 0.8:
                continue
            lo, hi = round(start * rate), round(end * rate)
            # Do not use overlapping talkers as the reference speaker.
            target = track.audio[lo:hi]
            if any(
                np.linalg.norm(t.audio[lo:hi]) > 0.21 * np.linalg.norm(target)
                for j, t in enumerate(tracks)
                if j != i
            ):
                continue
            x = track.audio[lo:hi][: 5 * rate]
            if len(x) < 0.8 * rate or np.mean(x * x) < 1e-9:
                continue
            tag = scores(engine, x)
            if tag["speech"] < 0.75 or tag["singing"] > 0.20:
                continue
            unit = np.pad(x, (0, round(0.07 * rate)))
            prompt = normalize_level(
                np.tile(unit, max(1, int(np.ceil(3.2 * rate / len(unit)))))
            )
            result.append(
                Cue(i, lo, hi, prompt, engine._embedder.embed(normalize_level(x), rate))
            )
            if sum(c.owner == i for c in result) >= 4:
                break
    return result


def prompted_part(
    engine: _DecomposerContext,
    mix: np.ndarray,
    voice: np.ndarray,
    cues: list[Cue],
    lo: int,
    hi: int,
) -> tuple[int, np.ndarray] | None:
    rate = engine.sample_rate
    eligible = [c for c in cues if c.hi <= lo or c.lo >= hi]
    if not eligible or np.mean(voice * voice) < 1e-8 or engine._extractor is None:
        return None
    vector = engine._embedder.embed(normalize_level(voice), rate)
    ranked = sorted(eligible, key=lambda c: float(vector @ c.vector), reverse=True)
    cue = ranked[0]
    affinity = float(vector @ cue.vector)
    min_match = engine.config.music_first_speaker_similarity
    rival = max(
        (float(vector @ c.vector) for c in ranked if c.owner != cue.owner), default=-1.0
    )
    if (
        affinity < min_match - 0.12
        or affinity - rival < engine.config.extraction_consistency_margin
    ):
        return None
    views = []
    for source in (voice, mix):
        padded = np.pad(source, (0, max(0, 4 * rate - len(source))))
        views.append(
            engine._extractor.extract(padded, reference=cue.prompt)[: len(source)]
        )
    if min(correlation(voice, z) for z in views) < 0.24 or correlation(*views) < 0.45:
        return None

    # Estimate a mask on the ORIGINAL vocal image. Keep only energy supported by
    # the two prompted extracts (with and without the accompaniment).
    def spec(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    v = spec(voice)
    weights = []
    for z in views:
        zf = spec(z)
        weights.append(np.clip((zf * v.conj()).real / (abs(v) ** 2 + 1e-12), 0, 1))
    y = istft(v * np.sqrt(weights[0] * weights[1]), nperseg=512, noverlap=384)[1][
        : len(voice)
    ].astype("float32")
    if (
        np.linalg.norm(y) < 0.16 * np.linalg.norm(voice)
        or scores(engine, y)["speech"] < 0.75
    ):
        return None
    vy = engine._embedder.embed(normalize_level(y), rate)
    if vy @ cue.vector < min_match or any(
        vy @ c.vector + engine.config.extraction_consistency_margin > vy @ cue.vector
        for c in eligible
        if c.owner != cue.owner
    ):
        return None
    return cue.owner, y


def voice_activity(engine, z):
    r = engine.sample_rate
    pad = round(0.25 * r)
    segments = engine._segmenter.segments(normalize_level(np.pad(z, (pad, pad))), r)
    return merge_intervals(
        [
            (
                max(0, (s.start_sample - pad) / r - 0.05),
                min(len(z) / r, (s.end_sample - pad) / r + 0.05),
            )
            for s in segments
            if s.end_sample > pad and s.start_sample < pad + len(z)
        ]
    )
