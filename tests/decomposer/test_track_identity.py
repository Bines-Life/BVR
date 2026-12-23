from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr.audio import normalize_level
from bvr.config import EngineConfig
from bvr.decomposer import Decomposer
from bvr.decomposer.types import _SpeechCandidate
from bvr.gallery import Gallery


def test_naming_uses_final_clips_and_gallery_model_without_changing_track(tmp_path):
    engine = object.__new__(Decomposer)
    engine._identity_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._engine_config = EngineConfig()
    engine._embedder = object()
    captured = []

    def embed(audio, rate):
        captured.append(audio)
        return np.array([0.0, 0.0, 1.0])

    engine._identity_embedder = SimpleNamespace(embed=embed)
    engine._gallery = Gallery(
        tmp_path / "voices.sqlite",
        model_id="test",
        model_sha256="test",
        embedding_dim=3,
    )
    # Different dimension from clustering; target passes only the gallery model's threshold.
    engine._gallery.upsert_profile("alice", np.array([np.sqrt(1 - 0.48**2), 0.0, 0.48]))
    audio = np.sin(np.arange(64000) * 0.27).astype("float32") * 0.1
    cluster = np.array([1.0, 0.0])
    candidate = _SpeechCandidate(
        audio, ((2.0, 3.0, 0.9), (0.0, 1.0, 0.9), (0.5, 1.0, 0.9)), cluster, 0.9, ()
    )
    assert engine._assign_known_identities([candidate]) == []
    assert candidate.speaker_id == "alice"
    assert candidate.identity_score == pytest.approx(0.48)
    np.testing.assert_allclose(
        captured[0], normalize_level(np.r_[audio[:16000], audio[32000:48000]])
    )
    assert candidate.audio is audio and candidate.embedding is cluster
    short = replace(candidate, clips=((0.0, 0.1, 0.9),))
    assert engine._assign_known_identities([short]) == [
        "track_identity_embedding_unavailable:1"
    ]
    assert short.speaker_id is None and len(captured) == 1


def test_full_span_render_clip_uses_only_detected_speech_for_naming():
    engine = object.__new__(Decomposer)
    engine._identity_config = EngineConfig()
    captured = []

    def embed(samples, _):
        captured.append(samples)
        return np.array([1.0, 0.0])

    engine._embedder = engine._identity_embedder = SimpleNamespace(embed=embed)
    engine._segmenter = SimpleNamespace(
        segments=lambda *_: [SimpleNamespace(start_sample=16000, end_sample=32000)]
    )
    audio = np.sin(np.arange(48000) * 0.12).astype(np.float32)
    candidate = _SpeechCandidate(
        audio,
        ((0.0, 3.0, 1.0),),
        np.array([0.0, 1.0]),
        1.0,
        (),
        identity_needs_vad=True,
    )
    np.testing.assert_array_equal(
        engine._track_identity_embedding(candidate), [1.0, 0.0]
    )
    np.testing.assert_allclose(captured[0], normalize_level(audio[16000:32000]))
    engine._segmenter = SimpleNamespace(segments=lambda *_: [])
    assert engine._track_identity_embedding(candidate) is None
    assert candidate.clips == ((0.0, 3.0, 1.0),) and candidate.audio is audio


def test_long_track_uses_bounded_windows_in_gallery_space():
    engine = object.__new__(Decomposer)
    engine._identity_config = EngineConfig(full_context_max_seconds=2.0)
    engine._embedder = object()
    sizes = []

    def embed(samples, rate):
        sizes.append(len(samples))
        return np.array([0.0, 1.0])

    engine._identity_embedder = SimpleNamespace(embed=embed)
    candidate = _SpeechCandidate(
        np.zeros(80000),
        ((0.0, 3.0, 1.0), (4.0, 5.0, 1.0)),
        np.array([1.0, 0.0]),
        1.0,
        (),
    )
    np.testing.assert_allclose(engine._track_identity_embedding(candidate), [0.0, 1.0])
    assert sizes == [32000, 32000, 32000]
