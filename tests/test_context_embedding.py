from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.engine import (
    VoiceprintEngine,
    _AnalysisInternal,
    _RegionInternal,
    _WindowInternal,
)
from bvr.types import AnalysisReport, AnalysisStatus, QualityReport, RegionReport
from bvr.vad import SpeechSegment


def _region(*, accepted: bool = True) -> _RegionInternal:
    report = RegionReport(
        index=0,
        start_seconds=0.0,
        end_seconds=2.0,
        accepted=accepted,
        denoised=False,
        quality_score=0.9 if accepted else 0.0,
        raw_speech_probability=0.95,
        final_speech_probability=0.95,
        interference_probability=0.05,
        residual_interference_probability=0.05,
        reasons=() if accepted else ("noise_dominated",),
    )
    return _RegionInternal(
        report=report,
        embedding=np.array([0.0, 1.0], dtype=np.float32) if accepted else None,
        windows=(
            (
                _WindowInternal(
                    start_seconds=0.0,
                    end_seconds=2.0,
                    embedding=np.array([0.0, 1.0], dtype=np.float32),
                    weight=1.0,
                ),
            )
            if accepted
            else ()
        ),
    )


def test_full_context_eligibility_requires_gate_consistency_and_limits() -> None:
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig()
    accepted = (_region(),)
    kwargs = {
        "duration_seconds": 30.0,
        "raw_region_count": 1,
        "regions": accepted,
        "speech_ratio": 0.80,
    }
    assert engine._can_use_full_context_embedding(**kwargs)
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "regions": (_region(accepted=False),)}
    )
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "speech_ratio": 0.39}
    )
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "duration_seconds": 60.01}
    )
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "raw_region_count": 2}
    )

    engine.config = EngineConfig(use_full_context_embedding=False)
    assert not engine._can_use_full_context_embedding(**kwargs)


def test_recipe_suffix_preserves_legacy_gallery_when_disabled() -> None:
    legacy = EngineConfig(use_full_context_embedding=False)
    assert (
        legacy.embedding_recipe_suffix
        == ":w2.000:h1.000:rms-20.0:peak-1.0"
    )
    current = EngineConfig()
    assert current.embedding_recipe_suffix.endswith(":ctx60.0:cr0.40:agg2")
    assert current.embedding_recipe_suffix != legacy.embedding_recipe_suffix


def test_match_threshold_uses_model_preset_unless_explicitly_overridden() -> None:
    assert EngineConfig(embedding_model="campplus").match_threshold == 0.50
    assert EngineConfig(embedding_model="eres2net_base").match_threshold == 0.525
    assert (
        EngineConfig(embedding_model="wespeaker_en_r34_lm").match_threshold == 0.42
    )
    assert (
        EngineConfig(
            embedding_model="wespeaker_en_r34_lm", match_threshold=0.47
        ).match_threshold
        == 0.47
    )


class _FakeGallery:
    def __init__(self) -> None:
        self.embedding: np.ndarray | None = None
        self.metadata: dict | None = None

    def upsert_profile(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        *,
        display_name: str | None = None,
        threshold: float | None = None,
        metadata: dict | None = None,
        enrollments: list[dict] | None = None,
        replace: bool = False,
    ) -> bool:
        self.embedding = np.asarray(embedding, dtype=np.float32)
        self.metadata = metadata
        return False


def _sample_analysis() -> _AnalysisInternal:
    region = _region()
    report = AnalysisReport(
        status=AnalysisStatus.READY,
        reason="speech_ready",
        duration_seconds=2.0,
        speech_seconds=1.5,
        speech_ratio=0.75,
        quality=QualityReport(
            accepted=True,
            score=0.9,
            peak_dbfs=-6.0,
            rms_dbfs=-20.0,
            clipping_ratio=0.0,
        ),
        regions=(region.report,),
        model_id="test",
    )
    return _AnalysisInternal(
        report=report,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        windows=region.windows,
        regions=(region,),
        consistency=1.0,
    )


@pytest.mark.parametrize("enabled, expected", [(True, [1.0, 0.0]), (False, [0.0, 1.0])])
def test_enrollment_aggregates_sample_embeddings_only_with_full_context(
    enabled: bool, expected: list[float]
) -> None:
    gallery = _FakeGallery()
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(use_full_context_embedding=enabled)
    engine._gallery = gallery
    engine._gallery_lock = threading.RLock()
    engine._analyze_internal = lambda source: _sample_analysis()  # type: ignore[method-assign]

    engine.enroll("alice", ["a.wav", "b.wav"])

    assert gallery.embedding is not None
    np.testing.assert_allclose(gallery.embedding, expected, atol=1e-6)
    assert gallery.metadata is not None
    assert gallery.metadata["embedding_aggregation"] == (
        "full_context_v1" if enabled else "gated_windows_v1"
    )
    assert gallery.metadata["enrollment_version"] == (2 if enabled else 1)


class _WholeSegmenter:
    def segments(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> list[SpeechSegment]:
        return [SpeechSegment(0, len(samples))]


class _LengthEmbedder:
    model_id = "fake-embedder"
    dim = 2

    def embed(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> np.ndarray:
        if len(samples) > 40000:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


@pytest.mark.parametrize("enabled", [True, False])
def test_analyze_uses_recording_embedding_only_when_enabled(
    tmp_path: Path, enabled: bool
) -> None:
    seconds = 4
    samples = (
        0.1 * np.sin(np.linspace(0.0, 100.0, seconds * 16000))
    ).astype(np.float32)
    path = tmp_path / "speech.wav"
    sf.write(path, samples, 16000)

    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(
        enable_semantic_filter=False,
        enable_denoiser=False,
        use_full_context_embedding=enabled,
        num_threads=1,
    )
    engine._segmenter = _WholeSegmenter()  # type: ignore[assignment]
    engine._semantic = None
    engine._denoiser = None
    engine._embedder = _LengthEmbedder()  # type: ignore[assignment]
    engine._speaker_model_id = "fake-embedder"

    internal = engine._analyze_internal(path)

    assert internal.report.status is AnalysisStatus.READY
    assert internal.embedding is not None
    np.testing.assert_allclose(
        internal.embedding, [1.0, 0.0] if enabled else [0.0, 1.0], atol=1e-6
    )


def test_decomposer_track_embedding_uses_shared_context_policy() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    decomposer._engine_config = EngineConfig(use_full_context_embedding=True)
    decomposer.sample_rate = 16000
    decomposer._embedder = _LengthEmbedder()  # type: ignore[assignment]
    audio = np.ones(4 * 16000, dtype=np.float32) * 0.1

    full = decomposer._embed_track(audio, [(0.0, 2.0)])
    gated = decomposer._embed_track(audio, [(0.0, 1.0)])

    np.testing.assert_allclose(full, [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(gated, [0.0, 1.0], atol=1e-6)
