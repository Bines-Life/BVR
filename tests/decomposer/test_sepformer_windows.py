from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.types import _SpeechCandidate

from .helpers import (
    _tone,
)


def test_windowed_sepformer_clusters_and_stitches_across_chunks() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    starts = (0, 6 * 16000, 9 * 16000)
    mixture = tones[0] + tones[1] + tones[2]
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(
                np.dot(
                    audio,
                    np.exp(-2j * np.pi * frequency * time),
                )
            )
            for frequency in frequencies
        ]
        index = int(np.argmax(projections))
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 3
    assert len(candidates) == 3
    assert silhouette > 0.9
    assert all(
        candidate.origins == ("sepformer:windowed_3mix",) for candidate in candidates
    )
    assert all(candidate.clips == ((0.0, 17.0, 0.9),) for candidate in candidates)
    assigned = {int(np.argmax(candidate.embedding)) for candidate in candidates}
    assert assigned == {0, 1, 2}


def test_windowed_sepformer_aligns_stem_polarity_before_stitching() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    mixture = tones[0] + tones[1]
    starts = (0, 6 * 16000, 9 * 16000)
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        first = tones[0][start : start + len(segment)]
        if call == 3:
            first = -first
        return first, tones[1][start : start + len(segment)], np.zeros_like(segment)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(2, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 2
    for candidate in candidates:
        active = candidate.audio
        assert float(np.sqrt(np.mean(active**2))) > 0.04
        index = int(np.argmax(candidate.embedding))
        correlation = float(
            np.dot(
                active.astype(np.float64),
                tones[index].astype(np.float64),
            )
        )
        assert correlation > 0.0


def test_windowed_sepformer_replaces_redundant_tail_window() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 26.1) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        12 * 16000,
        round(18.1 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 4
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_keeps_redundant_tail_with_short_context() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 14.5) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        round(6.5 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 3
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_keeps_distinct_tail_window() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 31.5) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        12 * 16000,
        18 * 16000,
        round(23.5 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 5
    assert len(candidates) == 3
    assert silhouette > 0.9
