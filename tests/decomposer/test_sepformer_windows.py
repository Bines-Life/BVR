from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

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


def test_windowed_sepformer_trims_clips_to_actual_activity() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    full_tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    sparse_third = np.zeros_like(full_tones[2])
    sparse_third[7 * 16000 : 9 * 16000] = full_tones[2][7 * 16000 : 9 * 16000]
    stems = (full_tones[0], full_tones[1], sparse_third)
    mixture = full_tones[0] + full_tones[1] + sparse_third
    starts = (0, 6 * 16000, 9 * 16000)
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return tuple(stem[start : start + len(segment)] for stem in stems)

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
    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 3
    sparse = next(
        candidate
        for candidate in candidates
        if int(np.argmax(candidate.embedding)) == 2
    )
    assert sparse.clips[0][0] == pytest.approx(7.0, abs=0.11)
    assert sparse.clips[0][1] == pytest.approx(9.0, abs=0.11)
    assert sparse.duration == pytest.approx(2.0, abs=0.22)
    assert np.max(np.abs(sparse.audio[: round(6.5 * 16000)])) == 0.0
    assert np.max(np.abs(sparse.audio[round(9.5 * 16000) :])) == 0.0
    assert all(
        float(np.sqrt(np.mean(candidate.audio**2))) > 0.01 for candidate in candidates
    )


def test_windowed_sepformer_preserves_continuous_quiet_cluster() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    duration = 60.0
    tones = [_tone(frequency, 1.0, duration) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = tuple(start * 16000 for start in (0, 6, 12, 18, 24, 30, 36, 42, 48, 52))
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        # SepFormer channels can use a much larger numeric scale than the
        # normalized mixture. A continuous quiet speaker must remain eligible
        # for stitching even when its relative per-window energy is low.
        return (
            8.0 * tones[0][start : start + len(segment)],
            8.0 * tones[1][start : start + len(segment)],
            0.4 * tones[2][start : start + len(segment)],
        )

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
    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 3
    quiet = next(
        candidate
        for candidate in candidates
        if int(np.argmax(candidate.embedding)) == 2
    )
    assert quiet.window_evidence == pytest.approx(0.05, abs=0.005)
    assert quiet.duration == pytest.approx(duration, abs=0.2)
    assert all(not candidate.window_diagnostics for candidate in candidates)


def test_windowed_sepformer_drops_direction_redundant_cluster() -> None:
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
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return (
            tones[0][start : start + len(segment)],
            tones[1][start : start + len(segment)],
            tones[0][start : start + len(segment)],
        )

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
    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 2
    assert silhouette > 0.95
    assert all(
        "windowed_duplicate_clusters_dropped:1" in candidate.window_diagnostics
        for candidate in candidates
    )


def test_windowed_candidate_pruning_removes_mixed_residual_and_keeps_quiet_speaker() -> (
    None
):
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    duration = 10.0
    main_audio = _tone(220.0, 0.2, duration)
    quiet_audio = _tone(440.0, 0.02, duration)
    mixed_audio = main_audio.copy()
    mixed_audio[4 * 16000 : 7 * 16000] += _tone(330.0, 0.2, 3.0)

    def candidate(
        index: int,
        clips: tuple[tuple[float, float, float], ...],
        embedding: list[float],
        evidence: float,
        silhouette: float,
        audio: np.ndarray,
    ) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=audio,
            clips=clips,
            embedding=np.asarray(embedding, dtype=np.float32),
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
            cluster_id=index,
            window_evidence=evidence,
            window_support=4,
            cluster_silhouette=silhouette,
        )

    main = candidate(
        0,
        ((0.0, 10.0, 0.9),),
        [1.0, 0.0, 0.0],
        1.0,
        0.5,
        main_audio,
    )
    second = candidate(
        1,
        ((0.0, 4.0, 0.9),),
        [0.0, 1.0, 0.0],
        0.7,
        0.4,
        _tone(330.0, 0.2, 4.0),
    )
    mixed_residual = candidate(
        2,
        ((4.0, 7.0, 0.9),),
        [0.85, 0.527, 0.0],
        0.8,
        0.03,
        mixed_audio,
    )
    quiet_speaker = candidate(
        3,
        ((0.0, 10.0, 0.9),),
        [0.0, 0.0, 1.0],
        0.05,
        0.03,
        quiet_audio,
    )

    kept, counts = engine._prune_windowed_candidates(
        [quiet_speaker, mixed_residual, second, main]
    )

    assert {int(np.argmax(item.embedding)) for item in kept} == {0, 1, 2}
    assert counts == {
        "duplicate_dropped": 0,
        "duplicate_merged": 0,
        "redundant_dropped": 1,
    }


def test_windowed_candidate_pruning_keeps_similar_orthogonal_speakers() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    duration = 10.0

    def candidate(
        index: int, frequency: float, embedding: list[float]
    ) -> _SpeechCandidate:
        audio = _tone(frequency, 0.2, duration)
        return _SpeechCandidate(
            audio=audio,
            clips=((0.0, duration, 0.9),),
            embedding=np.asarray(embedding, dtype=np.float32),
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
            cluster_id=index,
            window_evidence=1.0 if index == 0 else 0.2,
            window_support=4,
            cluster_silhouette=0.03,
        )

    first = candidate(0, 220.0, [0.95, 0.31, 0.0])
    second = candidate(1, 440.0, [0.94, 0.34, 0.0])

    kept, counts = engine._prune_windowed_candidates([first, second])

    assert kept == [first, second] or kept == [second, first]
    assert counts == {
        "duplicate_dropped": 0,
        "duplicate_merged": 0,
        "redundant_dropped": 0,
    }


def test_windowed_candidate_pruning_merges_complementary_same_speaker_views() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    duration = 6.0
    time = np.arange(round(duration * 16000), dtype=np.float64) / 16000.0
    base = (0.2 * np.sin(2.0 * np.pi * 220.0 * time)).astype(np.float32)
    extra = np.zeros_like(base)
    extra[3 * 16000 :] = (0.2 * np.sin(2.0 * np.pi * 440.0 * time[3 * 16000 :])).astype(
        np.float32
    )
    mixture = base + extra
    first = _SpeechCandidate(
        audio=base,
        clips=((0.0, duration, 0.9),),
        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        cluster_id=0,
        window_evidence=1.0,
        window_support=4,
        cluster_silhouette=0.4,
    )
    complementary = _SpeechCandidate(
        audio=mixture,
        clips=((0.0, duration, 0.9),),
        embedding=np.array([0.9, 0.4358899, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        cluster_id=1,
        window_evidence=0.4,
        window_support=4,
        cluster_silhouette=0.02,
    )

    kept, counts = engine._prune_windowed_candidates(
        [complementary, first],
        mixture=mixture,
    )

    assert len(kept) == 1
    assert kept[0].cluster_id == 0
    assert kept[0].duration == pytest.approx(duration)
    assert float(np.linalg.norm(mixture - kept[0].audio)) < float(
        np.linalg.norm(mixture - base)
    )
    assert counts == {
        "duplicate_dropped": 0,
        "duplicate_merged": 1,
        "redundant_dropped": 0,
    }


def test_windowed_candidate_pruning_merges_disjoint_turns_of_same_speaker() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    embedding = np.array([1.0, 0.0], dtype=np.float32)
    first_audio = np.zeros(10 * 16000, dtype=np.float32)
    first_audio[: 4 * 16000] = _tone(220.0, 0.2, 4.0)
    second_audio = np.zeros(10 * 16000, dtype=np.float32)
    second_audio[6 * 16000 :] = _tone(220.0, 0.2, 4.0)
    first = _SpeechCandidate(
        audio=first_audio,
        clips=((0.0, 4.0, 0.9),),
        embedding=embedding,
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        window_evidence=0.8,
        window_support=2,
        cluster_silhouette=0.4,
    )
    second = _SpeechCandidate(
        audio=second_audio,
        clips=((6.0, 10.0, 0.9),),
        embedding=embedding,
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        window_evidence=0.7,
        window_support=2,
        cluster_silhouette=0.4,
    )

    kept, counts = engine._prune_windowed_candidates([second, first])

    assert len(kept) == 1
    assert kept[0].duration == pytest.approx(8.0)
    assert counts["duplicate_merged"] == 1
    assert counts["duplicate_dropped"] == 0
