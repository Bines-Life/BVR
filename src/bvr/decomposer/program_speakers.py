"""Match separator outputs on the dialogue bus to waveforms already found in the mix."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.signal import istft, stft

from .context import _DecomposerContext
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _distinct_voices, _simultaneous, _speech_excerpts
from .sung_evidence import correlation
from .types import _SpeechCandidate

ORIGIN = "stereo:dialogue_over_song"


def _project(
    dialogue: np.ndarray, groups: list[np.ndarray], rate: int
) -> list[np.ndarray]:
    if len(groups) == 1:
        return [dialogue]

    def spec(a):
        return stft(a, nperseg=512, noverlap=384)[2]

    g = np.stack([spec(x) for x in groups])
    p = np.abs(g) ** 2
    cut = round(3700 * 512 / rate)
    p[:, cut:] = p[:, round(2100 * 512 / rate) : cut].mean(axis=1, keepdims=True)
    p += 1e-16
    z = g + p / p.sum(axis=0) * (spec(dialogue) - g.sum(axis=0))
    return [
        istft(x, nperseg=512, noverlap=384)[1][: len(dialogue)].astype("float32")
        for x in z
    ]


def guided_window(
    engine: _DecomposerContext, dialogue: np.ndarray, guides: list[_SpeechCandidate]
) -> dict[int, _SpeechCandidate] | None:
    if not guides or engine._blind_separator is None:
        return None
    raw = np.column_stack(engine._blind_separator.separate(dialogue)).astype(np.float64)
    if raw.shape != (len(dialogue), 3) or not np.all(np.isfinite(raw)):
        return None
    gains, _, rank, _ = np.linalg.lstsq(raw, dialogue, rcond=None)
    if rank < 2:
        return None
    images = (raw * gains).T.astype("float32")
    total = np.linalg.norm(dialogue)
    grouped: dict[int, list[np.ndarray]] = {}
    for source in images:
        if np.linalg.norm(source) < 0.10 * total:
            continue
        affinity = np.array([correlation(source, g.audio) for g in guides])
        order = np.argsort(affinity)
        best = int(order[-1])
        if affinity[best] < 0.48 or (
            len(order) > 1 and affinity[best] - affinity[order[-2]] < 0.16
        ):
            return None
        grouped.setdefault(best, []).append(source)
    if not 1 <= len(grouped) <= engine.config.max_speakers:
        return None
    # An old track may itself have merged two real speakers. Never use that
    # guide as a reason to collapse independently verified voices on the bus.
    for parts in grouped.values():
        if len(parts) == 1:
            continue
        previous: list[_SpeechCandidate] = []
        for z in parts:
            probe = engine._analyze_candidate(z, ORIGIN)
            if probe is None:
                return None
            for p in previous:
                if (
                    p.embedding @ probe.embedding
                    < engine._engine_config.match_threshold
                ):
                    return None
            previous.append(probe)
    ordered = sorted(grouped)
    signals = _project(
        dialogue,
        [sum(grouped[k], start=np.zeros_like(dialogue)) for k in ordered],
        engine.sample_rate,
    )
    result = []
    for i, z in zip(ordered, signals, strict=True):
        g = guides[i]
        c = engine._analyze_candidate(z, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, z, engine.sample_rate, engine.config.fade_ms)
        engine._assign_known_identities([c])
        if g.speaker_id and g.speaker_id != c.speaker_id:
            return None
        result.append(
            replace(
                c,
                origins=(
                    ORIGIN,
                    "sepformer:spatial_dialogue_guides",
                    *(f"guide:{o}" for o in g.origins),
                ),
            )
        )
    for a, b in combinations(result, 2):
        if a.embedding @ b.embedding >= engine._engine_config.match_threshold or (
            a.speaker_id and a.speaker_id == b.speaker_id
        ):
            return None
        if _simultaneous(a.audio, b.audio, engine.sample_rate):
            v, w = _speech_excerpts(engine, a), _speech_excerpts(engine, b)
            if (
                v is None
                or w is None
                or not _distinct_voices(
                    v,
                    w,
                    engine._engine_config.match_threshold,
                    engine.config.extraction_consistency_margin,
                )
            ):
                return None
    return dict(zip(ordered, result, strict=True))
