from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.types import _SpeechCandidate


def test_sepformer_frontend_keeps_only_active_blind_streams() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate

    first = np.zeros(1600, dtype=np.float32)
    first[:400] = 1.0
    first[400:800] = -1.0
    second = np.zeros(1600, dtype=np.float32)
    second[800:1200] = 1.0
    second[1200:] = -1.0
    inactive = np.tile(np.array([1.0, -1.0], dtype=np.float32), 800)
    mixture = first + second
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (inactive, first, second),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = np.array(
            [np.dot(audio, first), np.dot(audio, second)], dtype=np.float32
        )
        if float(np.linalg.norm(embedding)) <= 1e-12:
            embedding = np.array([0.0, 1.0], dtype=np.float32)
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    residual, candidates, _, covered, fallbacks, echo_collapse = (
        engine._separate_initial_speakers(
            mixture,
            prototypes={},
            diarization_cluster_ids=set(),
            estimated_target=2,
            next_cluster_id=0,
        )
    )

    assert len(candidates) == 2
    assert all(item.origins == ("sepformer:sepformer_3mix",) for item in candidates)
    assert covered == set()
    assert fallbacks == 0
    assert echo_collapse is False
    assert float(np.max(np.abs(residual))) < 1e-5


def test_sepformer_merges_delayed_echo_masks_when_count_is_unknown() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate

    direct = np.sin(np.linspace(0.0, 113.0, 16000)).astype(np.float32)
    delay = 1600
    echo = np.zeros_like(direct)
    echo[delay:] = 0.6 * direct[:-delay]
    mixture = direct + echo
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (direct, echo, np.zeros_like(direct)),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 1.0, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    residual, candidates, _, _, _, echo_collapse = engine._separate_initial_speakers(
        mixture,
        prototypes={},
        diarization_cluster_ids=set(),
        estimated_target=2,
        next_cluster_id=0,
    )

    assert echo_collapse is True
    assert len(candidates) == 1
    assert float(np.max(np.abs(residual))) < 1e-4


def test_sepformer_keeps_similar_speakers_without_delayed_echo() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    first = np.tile(np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32), 400)
    second = np.tile(np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32), 400)
    mixture = first + second
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (first, second, np.zeros_like(first)),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = (
            np.array([1.0, 0.0], dtype=np.float32)
            if float(np.dot(audio, first)) >= float(np.dot(audio, second))
            else np.array([0.85, 0.5268], dtype=np.float32)
        )
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    _, candidates, _, _, _, echo_collapse = engine._separate_initial_speakers(
        mixture,
        prototypes={},
        diarization_cluster_ids=set(),
        estimated_target=2,
        next_cluster_id=0,
    )

    assert echo_collapse is False
    assert len(candidates) == 2


def test_sepformer_does_not_expand_single_speaker_estimate_without_strong_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    rng = np.random.default_rng(20261217)
    stems = tuple(rng.normal(size=16000).astype(np.float32) for _ in range(3))
    mixture = stems[0] + stems[1] + stems[2]
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: stems,
    )
    monkeypatch.setattr(
        Decomposer,
        "_lagged_waveform_correlation",
        classmethod(lambda cls, first, second, sample_rate: 0.0),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 1.0, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    _, candidates, _, _, _, echo_collapse = engine._separate_initial_speakers(
        mixture,
        prototypes={},
        diarization_cluster_ids=set(),
        estimated_target=1,
        next_cluster_id=0,
    )

    assert echo_collapse is False
    assert len(candidates) == 1


@pytest.mark.parametrize("same_voice,expected_count", [(False, 2), (True, 1)])
def test_quieter_mask_requires_repeated_distinct_voice(same_voice, expected_count):
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    engine._engine_config = EngineConfig()
    rate = engine.sample_rate = 16000
    time = np.arange(3 * rate) / rate
    first = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    second = (0.42 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    engine._blind_separator = SimpleNamespace(
        separate=lambda _: (first, second, first * 0)
    )

    def embed(samples, sample_rate):
        peak_hz = np.argmax(np.abs(np.fft.rfft(samples))) * sample_rate / len(samples)
        # Both voices pass the ordinary same-speaker cutoff against one another.
        return (
            np.array([1.0, 0.0])
            if same_voice or peak_hz < 300
            else np.array([0.8, 0.6])
        )

    engine._embedder = SimpleNamespace(embed=embed)
    engine._analyze_candidate = lambda audio, origin: _SpeechCandidate(
        audio, ((0.0, 3.0, 1.0),), embed(audio, rate), 1.0, (origin,)
    )
    engine._gate_candidate_regions = lambda candidate, *_: candidate
    residual, candidates, *_ = engine._separate_initial_speakers(
        first + second, {}, set(), 1, 0
    )
    assert len(candidates) == expected_count
    if not same_voice:
        assert "sepformer:voiceprint_recovery" in candidates[1].origins
        np.testing.assert_allclose(residual, 0, atol=1e-6)


def test_unconfirmed_residual_is_searched_but_kept_in_background():
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    engine._engine_config = EngineConfig()
    rate = engine.sample_rate = 16000
    audio = np.linspace(-0.1, 0.1, rate, dtype=np.float32)
    candidate = _SpeechCandidate(
        audio, ((0, 1, 1.0),), np.array([0.0, 1.0]), 1.0, ("voxlock:blind_peel",)
    )
    seeds = [SimpleNamespace(embedding=np.array([1.0, 0.0])) for _ in range(3)]
    state = SimpleNamespace(
        residual=audio.copy(),
        allow_voxlock_residual=True,
        candidates=list(seeds),
        frontend_candidates=seeds,
        estimated_target=3,
        prototypes={},
        covered_clusters=set(),
    )
    engine._extractor = SimpleNamespace(extract=lambda *_args, **_kwargs: audio)
    engine._analyze_candidate = lambda *_: candidate
    engine._has_unresolved_speech = lambda _: True
    engine._align_blind_candidate = lambda *_: (candidate, 0, True)
    # One second of total speech cannot supply two disjoint 0.8 s views.
    searched = []
    engine._segmenter = SimpleNamespace(
        segments=lambda samples, _: searched.append(samples) or []
    )
    engine._run_blind_peeling(state)
    np.testing.assert_array_equal(searched[0], np.zeros_like(audio))
    np.testing.assert_array_equal(state.residual, audio)
    assert state.candidates == seeds and not state.covered_clusters


def test_continuous_sepformer_stem_is_not_vad_masked() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(continuous_sepformer_stems=True)
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._semantic = None
    engine._embedder = SimpleNamespace(
        embed=lambda samples, rate: np.array([1.0, 0.0], dtype=np.float32)
    )
    engine._segmenter = SimpleNamespace(
        segments=lambda *args: (_ for _ in ()).throw(
            AssertionError("continuous stems must not be VAD masked")
        )
    )
    audio = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)

    candidate = engine._analyze_separated_stem(audio, "sepformer:sepformer_3mix")

    assert candidate is not None
    assert np.array_equal(candidate.audio, audio)
    assert candidate.clips == ((0.0, 0.1, 1.0),)


def test_sepformer_residual_pass_keeps_only_novel_speakers() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    t = np.arange(1600, dtype=np.float32) / 16000.0
    known = np.sin(2 * np.pi * 180.0 * t).astype(np.float32)
    novel = np.sin(2 * np.pi * 310.0 * t).astype(np.float32)
    residual = known + novel
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (known, novel, np.zeros_like(novel)),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = np.array(
            [np.dot(audio, known), np.dot(audio, novel)], dtype=np.float32
        )
        if float(np.linalg.norm(embedding)) <= 1e-12:
            embedding = np.array([1.0, 0.0], dtype=np.float32)
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze
    existing = _SpeechCandidate(
        audio=known,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:sepformer_3mix",),
        cluster_id=0,
    )
    candidates = [existing]
    prototypes = {0: existing.embedding}

    updated, result, _, _, _ = engine._recover_speakers_with_sepformer(
        residual,
        candidates,
        prototypes,
        {0},
        1,
    )

    assert len(result) == 2
    assert result[1].origins == ("sepformer:residual_pass",)
    assert float(np.linalg.norm(updated)) < float(np.linalg.norm(residual))
