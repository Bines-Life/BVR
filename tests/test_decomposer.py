from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bvr.audio import MasterAudio
from bvr.config import EngineConfig
from bvr.decomposer import (
    Decomposer,
    DecompositionConfig,
    _fade_regions,
    _normalized_with_gain,
    _resample_to_master,
    _SpeechCandidate,
)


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
        },
    )()
    same_wave = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32) * 0.5,
            "embedding": np.array([0.0, 1.0], dtype=np.float32),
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
        },
    )()
    assert engine._duplicate_index(same_wave, [first]) == 0
    assert engine._duplicate_index(different, [first]) is None


def test_known_identity_mapping_uses_selected_model_threshold() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k=1: [
            {
                "score": 0.44,
                "threshold": None,
                "speaker_id": "alice",
                "display_name": "Alice",
            }
        ]
    )
    candidate = SimpleNamespace(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        speaker_id=None,
        display_name=None,
        identity_score=None,
    )

    engine._assign_known_identities([candidate])

    assert candidate.speaker_id == "alice"
    assert candidate.identity_score == 0.44


def test_known_identity_mapping_withholds_close_candidates() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k=2: [
            {
                "score": 0.58,
                "threshold": None,
                "speaker_id": "alice",
                "display_name": "Alice",
            },
            {
                "score": 0.55,
                "threshold": None,
                "speaker_id": "bob",
                "display_name": "Bob",
            },
        ]
    )
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    engine._assign_known_identities([candidate])

    assert candidate.speaker_id is None
    assert candidate.display_name is None
    assert candidate.identity_score is None
    assert candidate.identity_ambiguous is True


def test_speech_track_models_report_actual_diarization_embedding() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(diarization_embedding="eres2net_base")
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == (
        "pyannote-segmentation-3.0",
        "eres2net_base",
        "voxlock",
    )


def test_ambiguous_identity_is_visible_in_track_notes() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
        identity_ambiguous=True,
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].speaker_id is None
    assert tracks[0].identity_score is None
    assert "identity withheld: top candidates are too close" in tracks[0].notes


def test_blind_extraction_records_voiceprint_model_used_for_analysis() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(
        voiceprint_model="wespeaker_en_r34_lm"
    )
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == ("voxlock", "wespeaker_en_r34_lm")
