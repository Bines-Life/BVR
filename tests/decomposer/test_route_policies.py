from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.types import _ConventionalState, _SpeechCandidate
from bvr.separation import DiarizationResult, DiarizationSegment


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (
            {
                "full_count": 2,
                "windowed_count": 2,
                "diarization_count": 2,
                "residual_ratio": 0.3,
                "windowed_silhouette": 0.8,
            },
            False,
        ),
        (
            {
                "full_count": 6,
                "windowed_count": 8,
                "diarization_count": 6,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.4,
            },
            True,
        ),
        (
            {
                "full_count": 4,
                "windowed_count": 4,
                "diarization_count": 4,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.6,
            },
            False,
        ),
        (
            {
                "full_count": 4,
                "windowed_count": 3,
                "diarization_count": 3,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.7,
            },
            True,
        ),
        (
            {
                "full_count": 3,
                "windowed_count": 4,
                "diarization_count": 1,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.0,
            },
            False,
        ),
    ],
)
def test_windowed_separation_selection_policy(
    kwargs: dict[str, object], expected: bool
) -> None:
    assert Decomposer._should_use_windowed_separation(**kwargs) is expected


def test_windowed_multiscale_selection_balances_recall_and_silhouette() -> None:
    def candidate() -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.ones(1600, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
        )

    candidates, silhouette = Decomposer._select_windowed_result(
        [
            ([candidate()], 0.35),
            ([candidate(), candidate(), candidate()], 0.3),
            ([candidate(), candidate()], 0.2),
        ],
        max_speakers=8,
    )

    assert len(candidates) == 3
    assert silhouette == 0.3
    clear, clear_silhouette = Decomposer._select_windowed_result(
        [([candidate()], 0.9), ([candidate(), candidate(), candidate()], 0.2)],
        max_speakers=8,
    )
    assert len(clear) == 1
    assert clear_silhouette == 0.9
    assert Decomposer._select_windowed_result([], max_speakers=8) == ([], 0.0)
    weak_extra, weak_silhouette = Decomposer._select_windowed_result(
        [
            ([candidate()], 0.35),
            ([candidate(), candidate(), candidate()], 0.0),
        ],
        max_speakers=8,
    )
    assert len(weak_extra) == 1
    assert weak_silhouette == 0.35


@pytest.mark.parametrize(
    "count,silhouette,max_speakers,expected",
    [
        (6, 0.23, 8, True),
        (5, 0.44, 8, True),
        (7, 0.46, 8, False),
        (8, 0.38, 8, False),
        (4, 0.62, 8, False),
    ],
)
def test_short_window_retry_is_limited_to_weak_low_count_results(
    count: int,
    silhouette: float,
    max_speakers: int,
    expected: bool,
) -> None:
    assert (
        Decomposer._should_retry_short_windows(count, silhouette, max_speakers)
        is expected
    )


@pytest.mark.parametrize(
    "counts,expected",
    [
        ([3, 4, 5, 5], True),
        ([3, 4, 5, 6], False),
        ([8], False),
        ([], False),
    ],
)
def test_dense_overlap_window_only_runs_when_all_scales_remain_small(
    counts: list[int], expected: bool
) -> None:
    assert Decomposer._should_try_dense_overlap_window(counts) is expected


def test_windowed_route_replaces_stale_frontend_fallback_count() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    engine._blind_separator = SimpleNamespace(num_sources=3)
    length = 9 * 16000
    time_axis = np.arange(length, dtype=np.float64) / 16000.0
    mixture = (0.2 * np.sin(2.0 * np.pi * 220.0 * time_axis)).astype(np.float32)
    candidates = [
        _SpeechCandidate(
            audio=mixture.copy(),
            clips=((0.0, 9.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[index],
            confidence=0.9,
            origins=("sepformer:sepformer_3mix",),
        )
        for index in range(3)
    ]
    windowed = [
        _SpeechCandidate(
            audio=mixture.copy(),
            clips=((0.0, 9.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[index],
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
        )
        for index in range(3)
    ]
    state = _ConventionalState(
        mixture_scaled=mixture,
        residual=mixture * 0.5,
        candidates=candidates,
        warnings=[],
        diarization=None,
        estimated_target=3,
        target_count=3,
        reference_diarization=None,
        prototypes={},
        diarization_cluster_ids=set(),
        next_cluster_id=3,
        covered_clusters=set(),
        mismatch_rejections=0,
        crosstalk_fallbacks=1,
        frontend_candidates=list(candidates),
        allow_voxlock_residual=True,
        prefer_diarization_extraction=False,
    )
    engine._separate_speakers_in_windows = lambda audio: (windowed, 0.8)
    engine._retry_windowed_variants = lambda audio, items, silhouette: (
        items,
        silhouette,
    )

    engine._maybe_switch_to_windowed_separation(state, engine._blind_separator)

    assert state.using_windowed_separation is True
    assert state.crosstalk_fallbacks == 0
    assert state.candidates == windowed
    assert state.allow_voxlock_residual is False


@pytest.mark.parametrize("residual_scale", [0.0, 1.0])
def test_sepformer_fourth_speaker_gates_trailing_voxlock_by_residual_energy(
    residual_scale: float,
) -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=6,
        enable_blind_speaker_discovery=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 1.0, 0),
                DiarizationSegment(1.0, 2.0, 1),
            ),
            num_speakers=5,
        )
    )
    engine._diarization_prototypes = lambda mixture, diarization: {}
    engine._blind_separator = SimpleNamespace(num_sources=3)
    base_audio = np.full(1600, 0.1, dtype=np.float32)

    def candidate(index: int, origin: str) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=base_audio.copy(),
            clips=((0.0, 0.1, 0.9),),
            embedding=np.eye(6, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    first_three = [candidate(index, "sepformer:sepformer_3mix") for index in range(3)]
    fourth = candidate(3, "sepformer:residual_pass")
    engine._separate_initial_speakers = lambda *args: (
        base_audio.copy(),
        list(first_three),
        3,
        set(),
        0,
        False,
    )
    engine._recover_speakers_with_sepformer = lambda *args: (
        base_audio.copy() * residual_scale,
        [*first_three, fourth],
        4,
        set(),
        0,
    )
    fifth_audio = np.concatenate(
        [np.ones(800, dtype=np.float32), -np.ones(800, dtype=np.float32)]
    )
    extract_calls = 0

    def extract(*args, **kwargs) -> np.ndarray:
        nonlocal extract_calls
        extract_calls += 1
        if residual_scale == 0.0:
            raise AssertionError(
                "VoxLock must stop when residual recovery leaves little energy"
            )
        return fifth_audio

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = lambda audio, origin: _SpeechCandidate(
        audio=np.asarray(audio, dtype=np.float32),
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=(origin,),
    )
    unresolved_calls = 0

    def has_unresolved_speech(residual: np.ndarray) -> bool:
        nonlocal unresolved_calls
        unresolved_calls += 1
        return unresolved_calls == 1

    engine._has_unresolved_speech = has_unresolved_speech
    engine._align_blind_candidate = lambda item, *args: (item, None, None)
    engine._segmenter = SimpleNamespace(segments=lambda *args: [])

    candidates, _, _ = engine._extract_speech_tracks(base_audio)

    assert extract_calls == int(residual_scale > 0.0)
    assert len(candidates) == 4 + int(residual_scale > 0.0)
    assert candidates[3].origins == ("sepformer:residual_pass",)
