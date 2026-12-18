from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bvr.audio import MasterAudio
from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.audio_ops import (
    _fade_regions,
    _normalized_with_gain,
    _resample_to_master,
)
from bvr.decomposer.types import _SpeechCandidate
from bvr.separation import DiarizationResult, DiarizationSegment


def test_normalization_gain_restores_original_scale() -> None:
    original = np.sin(np.linspace(0, 20, 16000)).astype(np.float32) * 0.02
    scaled, gain = _normalized_with_gain(original)
    assert gain > 1.0
    assert float(np.sqrt(np.mean(scaled**2))) > float(np.sqrt(np.mean(original**2)))
    np.testing.assert_allclose(scaled / gain, original - original.mean(), atol=1e-5)


def test_region_mask_zeros_outside_and_applies_fade() -> None:
    samples = np.ones(16000, dtype=np.float32)
    result = _fade_regions(samples, 16000, [(0.25, 0.75)], fade_ms=10)
    assert np.all(result[:4000] == 0)
    assert np.all(result[12000:] == 0)
    assert result[8000] == 1.0
    assert result[4000] == 0.0
    assert 0.0 < result[4001] < result[4080] < 1.0


def test_resample_to_master_aligns_exact_length() -> None:
    master = MasterAudio(
        samples=np.zeros((44100 * 2, 2), dtype=np.float32),
        sample_rate=44100,
    )
    aligned = _resample_to_master(np.ones(16000, dtype=np.float32), 16000, master)
    assert aligned.shape == (88200,)
    assert aligned.dtype == np.float32


def test_duplicate_detection_prefers_aligned_waveform_over_blended_embedding() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    first = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32),
            "embedding": np.array([1.0, 0.0], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    same_wave = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32) * 0.5,
            "embedding": np.array([0.0, 1.0], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    different = type(
        "CandidateLike",
        (),
        {
            "audio": np.concatenate(
                [np.ones(8000, dtype=np.float32), -np.ones(8000, dtype=np.float32)]
            ),
            "embedding": np.array([0.85, 0.52], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    assert engine._duplicate_index(same_wave, [first]) == 0
    assert engine._duplicate_index(different, [first]) is None


def test_duplicate_detection_does_not_waveform_merge_distinct_anonymous_clusters() -> (
    None
):
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    first = _SpeechCandidate(
        audio=np.ones(16000, dtype=np.float32),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
        cluster_id=0,
    )
    different_cluster = _SpeechCandidate(
        audio=np.ones(16000, dtype=np.float32),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.array([0.85, 0.5268], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:1+voxlock",),
        cluster_id=1,
    )

    assert engine._duplicate_index(different_cluster, [first]) is None


def test_final_candidate_selection_uses_count_hint_but_keeps_strong_blind_pair() -> (
    None
):
    def candidate(duration: float) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.zeros(1, dtype=np.float32),
            clips=((0.0, duration, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=("voxlock:blind_peel",),
        )

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)

    pruned = engine._select_final_candidates(
        [candidate(0.79), candidate(5.2), candidate(0.96)], 2
    )
    strong_pair = engine._select_final_candidates([candidate(6.8), candidate(5.3)], 1)
    weak_fragment = engine._select_final_candidates([candidate(9.8), candidate(2.3)], 1)
    engine.config = DecompositionConfig(num_speakers=1, max_speakers=4)
    explicit_one = engine._select_final_candidates([candidate(6.8), candidate(5.3)], 1)
    engine.config = DecompositionConfig(max_speakers=4)
    undercounted = engine._select_final_candidates(
        [candidate(5.2), candidate(4.1), candidate(2.2), candidate(0.7)], 2
    )
    empty = engine._select_final_candidates([], 2)

    assert [item.duration for item in pruned] == [5.2, 0.96]
    assert [item.duration for item in strong_pair] == [6.8, 5.3]
    assert [item.duration for item in weak_fragment] == [9.8]
    assert [item.duration for item in explicit_one] == [6.8]
    assert [item.duration for item in undercounted] == [5.2, 4.1, 2.2]
    assert empty == []


def test_blind_discovery_can_exceed_diarization_count_with_strong_tracks() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=4,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 5.0, 0),
                DiarizationSegment(5.0, 9.0, 1),
            ),
            num_speakers=2,
        )
    )
    engine._diarization_prototypes = lambda mixture, diarization: {
        0: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    call_count = 0
    durations = [5.0, 4.0, 2.5, 2.0]

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        index = call_count - 1
        return _SpeechCandidate(
            audio=audio,
            clips=((float(index * 4), float(index * 4 + durations[index]), 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    def extract(samples: np.ndarray, reference=None):
        nonlocal call_count
        call_count += 1
        time = np.arange(len(samples), dtype=np.float32) / 16000.0
        frequency = 110.0 * call_count
        return (0.001 * np.sin(2.0 * np.pi * frequency * time)).astype(np.float32)

    engine._extractor = SimpleNamespace(extract=extract)
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [])
    engine._analyze_candidate = analyze
    engine._has_unresolved_speech = lambda residual: call_count < 4
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    mixture = np.full(32000, 0.05, dtype=np.float32)

    candidates, _, _ = engine._extract_speech_tracks(mixture)

    assert call_count == 4
    assert len(candidates) == 4
    assert {candidate.cluster_id for candidate in candidates} == {0, 1, 2, 3}


def test_blind_peeling_subtracts_accepted_audio_instead_of_full_proposal() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = None
    checks = 0

    def unresolved(residual: np.ndarray) -> bool:
        nonlocal checks
        checks += 1
        return checks == 1

    engine._has_unresolved_speech = unresolved
    proposed = np.full(16000, 0.2, dtype=np.float32)
    accepted = proposed.copy()
    accepted[:8000] = 0.0
    engine._extractor = SimpleNamespace(
        extract=lambda samples, reference=None: proposed
    )
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [])
    engine._analyze_candidate = lambda audio, origin: _SpeechCandidate(
        audio=accepted,
        clips=((0.5, 1.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=(origin,),
    )
    mixture = np.full(16000, 0.5, dtype=np.float32)

    candidates, residual, _ = engine._extract_speech_tracks(mixture)

    assert len(candidates) == 1
    # Proposal was rejected in the first half, so that region must remain in
    # the residual for a later blind pass.
    assert np.allclose(residual[:8000], mixture[:8000])
    assert np.allclose(residual[8000:], mixture[8000:] - proposed[8000:])


def test_blind_peeling_falls_back_to_residual_vad_anchor() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=2,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = None
    engine._has_unresolved_speech = lambda residual: True
    anchor = SimpleNamespace(start_sample=0, end_sample=16000)
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [anchor])
    calls: list[np.ndarray | None] = []
    proposed = np.full(16000, 0.1, dtype=np.float32)

    def extract(samples: np.ndarray, reference=None):
        calls.append(None if reference is None else reference)
        return proposed

    def analyze(audio: np.ndarray, origin: str):
        if reference_is_none(calls):
            return None
        return _SpeechCandidate(
            audio=audio,
            clips=((0.0, 1.0, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=(origin,),
        )

    def reference_is_none(history: list[np.ndarray | None]) -> bool:
        return bool(history and history[-1] is None)

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = analyze

    candidates, _, _ = engine._extract_speech_tracks(
        np.full(16000, 0.3, dtype=np.float32)
    )

    assert len(calls) == 2
    assert calls[0] is None
    assert calls[1] is not None
    assert len(candidates) == 1
    assert candidates[0].origins == ("voxlock:residual_anchor",)
