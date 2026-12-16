from __future__ import annotations

import numpy as np

from bvr.config import DenoiseMode, EngineConfig
from bvr.engine import VoiceprintEngine
from bvr.types import SemanticAssessment


class FakeSemantic:
    def __init__(self, values):
        self.values = iter(values)

    def assess(self, samples, sample_rate=16000):
        return next(self.values)


class FakeDenoiser:
    def __init__(self):
        self.calls = 0

    def denoise(self, samples, sample_rate=16000):
        self.calls += 1
        return np.asarray(samples, dtype=np.float32)


def engine_with(final, mode=DenoiseMode.AUTO):
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(denoise_mode=mode, num_threads=1)
    engine._semantic = FakeSemantic([final])
    engine._denoiser = FakeDenoiser()
    return engine


def test_clean_speech_uses_raw_audio_without_denoising() -> None:
    engine = engine_with(
        SemanticAssessment(speech_probability=0.99, interference_probability=0.0),
    )
    raw = np.ones(16000, dtype=np.float32) * 0.1
    selected = engine._select_variant(
        raw, SemanticAssessment(speech_probability=0.99, interference_probability=0.01)
    )
    assert selected is not None
    assert selected[1] is False
    assert engine._denoiser.calls == 0


def test_low_raw_speech_evidence_never_uses_denoiser_hallucination() -> None:
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(denoise_mode=DenoiseMode.AUTO, num_threads=1)
    engine._semantic = FakeSemantic([])
    engine._denoiser = FakeDenoiser()
    raw = np.ones(16000, dtype=np.float32) * 0.05
    result = engine._select_variant(
        raw,
        SemanticAssessment(speech_probability=0.03, interference_probability=0.9),
    )
    assert result is None
    assert engine._denoiser.calls == 0


def test_denoising_rescues_speech_with_real_raw_evidence() -> None:
    engine = engine_with(
        SemanticAssessment(speech_probability=0.90, interference_probability=0.05),
    )
    raw = np.ones(16000, dtype=np.float32) * 0.05
    result = engine._select_variant(
        raw, SemanticAssessment(speech_probability=0.20, interference_probability=0.70)
    )
    assert result is not None
    assert result[1] is True
    assert "denoised_for_embedding" in result[4]
