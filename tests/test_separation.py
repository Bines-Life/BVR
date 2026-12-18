from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import bvr.separation.diarizer as diarizer_module
from bvr.cli import build_parser
from bvr.decomposer import DecompositionConfig
from bvr.separation import (
    DiarizationResult,
    DiarizationSegment,
    SpleeterSeparator,
    pad_diarization_segments,
)


def test_boundary_padding_expands_into_free_time_and_clips_to_duration() -> None:
    segments = [DiarizationSegment(start=1.0, end=2.0, speaker=0)]

    padded = pad_diarization_segments(segments, 0.25, duration_seconds=4.0)

    assert padded == (DiarizationSegment(start=0.75, end=2.25, speaker=0),)
    at_end = pad_diarization_segments(
        [DiarizationSegment(start=3.0, end=4.0, speaker=0)],
        0.5,
        duration_seconds=4.0,
    )
    assert at_end == (DiarizationSegment(start=2.5, end=4.0, speaker=0),)


def test_boundary_padding_keeps_original_overlap_and_fills_short_gap() -> None:
    original = [
        DiarizationSegment(start=0.0, end=1.0, speaker=0),
        DiarizationSegment(start=1.2, end=2.0, speaker=1),
    ]

    padded = pad_diarization_segments(original, 0.25, duration_seconds=3.0)

    assert padded == (
        DiarizationSegment(start=0.0, end=1.2, speaker=0),
        DiarizationSegment(start=1.0, end=2.25, speaker=1),
    )
    overlapping = [
        DiarizationSegment(start=0.0, end=2.0, speaker=0),
        DiarizationSegment(start=1.0, end=1.5, speaker=1),
    ]
    assert pad_diarization_segments(overlapping, 0.3, duration_seconds=3.0) == (
        DiarizationSegment(start=0.0, end=2.3, speaker=0),
        DiarizationSegment(start=1.0, end=1.5, speaker=1),
    )


def test_boundary_padding_merges_same_speaker_runs_and_can_be_disabled() -> None:
    original = [
        DiarizationSegment(start=0.0, end=1.0, speaker=0, confidence=0.8),
        DiarizationSegment(start=1.1, end=2.0, speaker=0, confidence=0.6),
    ]

    assert pad_diarization_segments(original, 0.25) == (
        DiarizationSegment(start=0.0, end=2.25, speaker=0, confidence=0.6),
    )
    assert pad_diarization_segments(original, 0.0) == tuple(original)
    with pytest.raises(ValueError, match="negative"):
        pad_diarization_segments(original, -0.1)


def test_decomposition_config_validates_boundary_padding() -> None:
    config = DecompositionConfig()
    assert config.diarization_boundary_padding_seconds == 0.25
    assert config.speaker_count_mode == "adaptive"
    assert config.diarization_embedding == "eres2net_base"
    assert config.min_speaker_eigengap == 0.01
    assert config.max_speakers == 8
    assert config.enforce_extraction_consistency is True
    assert config.enable_crosstalk_gating is True
    assert config.music_first_speaker_similarity == 0.50
    assert (
        DecompositionConfig(
            diarization_boundary_padding_seconds=0.0
        ).diarization_boundary_padding_seconds
        == 0.0
    )
    with pytest.raises(ValueError, match="diarization_boundary_padding_seconds"):
        DecompositionConfig(diarization_boundary_padding_seconds=-0.1)
    with pytest.raises(ValueError, match="speaker_count_mode"):
        DecompositionConfig(speaker_count_mode="fixed")
    with pytest.raises(ValueError, match="extraction_consistency_threshold"):
        DecompositionConfig(extraction_consistency_threshold=1.2)
    with pytest.raises(ValueError, match="music_first_speaker_similarity"):
        DecompositionConfig(music_first_speaker_similarity=1.2)


def test_cli_exposes_boundary_padding_and_zero_disables_it() -> None:
    parser = build_parser()
    diarize = parser.parse_args(["diarize", "meeting.wav", "--boundary-padding", "0"])
    decompose = parser.parse_args(["decompose", "meeting.wav", "--out", "project"])

    assert diarize.boundary_padding == 0.0
    assert decompose.diarization_boundary_padding == 0.25
    assert diarize.speaker_count_mode == "adaptive"
    assert decompose.speaker_count_mode == "adaptive"
    assert diarize.embedding == "eres2net_base"
    assert decompose.diarization_embedding == "eres2net_base"
    assert diarize.max_speakers == 8
    assert decompose.max_speakers == 8
    adaptive = parser.parse_args(
        [
            "decompose",
            "meeting.wav",
            "--out",
            "project",
            "--speaker-count-mode",
            "threshold",
            "--min-speaker-eigengap",
            "0.2",
            "--music-first-speaker-similarity",
            "0.62",
            "--no-extraction-consistency",
            "--no-crosstalk-gating",
        ]
    )
    assert adaptive.speaker_count_mode == "threshold"
    assert adaptive.min_speaker_eigengap == 0.2
    assert adaptive.no_extraction_consistency is True
    assert adaptive.no_crosstalk_gating is True
    assert adaptive.music_first_speaker_similarity == 0.62


def test_sherpa_diarizer_enables_cluster_confidence_and_pads_segments(
    tmp_path, monkeypatch
) -> None:
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")
    captured = {}

    class FakeDiarizer:
        sample_rate = 16000

        def __init__(self, config):
            captured["config"] = config

        def process(self, audio):
            segments = [
                SimpleNamespace(
                    start=1.0,
                    end=2.0,
                    speaker=0,
                    confidence=0.7,
                )
            ]
            return SimpleNamespace(
                sort_by_start_time=lambda: segments,
                num_speakers=1,
            )

    monkeypatch.setattr(
        diarizer_module.sherpa_onnx,
        "OfflineSpeakerDiarization",
        FakeDiarizer,
    )
    diarizer = diarizer_module.SherpaDiarizer(
        segmentation,
        embedding,
        cluster_threshold=0.85,
        boundary_padding_seconds=0.25,
        speaker_count_mode="threshold",
        num_threads=1,
    )
    result = diarizer.process(np.zeros(3 * 16000, dtype=np.float32))

    assert captured["config"].clustering.compute_confidence is True
    assert captured["config"].clustering.threshold == pytest.approx(0.85)
    assert result.segments == (
        DiarizationSegment(
            start=0.75,
            end=2.25,
            speaker=0,
            confidence=0.7,
        ),
    )
    assert result.raw_segments == (
        DiarizationSegment(
            start=1.0,
            end=2.0,
            speaker=0,
            confidence=0.7,
        ),
    )


def test_adaptive_diarizer_delegates_to_chunk_slot_backend(
    tmp_path, monkeypatch
) -> None:
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")
    captured = {}

    class FakeAdaptiveDiarizer:
        def __init__(self, segmentation_model, embedding_model, **kwargs):
            captured["models"] = (segmentation_model, embedding_model)
            captured["kwargs"] = kwargs
            self.sample_rate = 16000

        def process(self, samples, sample_rate):
            captured["samples"] = len(samples)
            captured["sample_rate"] = sample_rate
            return DiarizationResult(
                segments=(DiarizationSegment(0.0, 1.0, 0),),
                num_speakers=1,
                clustering={"estimated": True, "num_speakers": 1},
            )

    monkeypatch.setattr(
        diarizer_module,
        "AdaptivePyannoteDiarizer",
        FakeAdaptiveDiarizer,
    )
    diarizer = diarizer_module.SherpaDiarizer(
        segmentation,
        embedding,
        boundary_padding_seconds=0.0,
        min_speaker_eigengap=0.2,
        max_speakers=5,
        num_threads=1,
    )

    result = diarizer.process(np.zeros(2 * 16000, dtype=np.float32))

    assert captured["models"] == (segmentation, embedding)
    assert captured["kwargs"]["max_speakers"] == 5
    assert captured["kwargs"]["min_speaker_eigengap"] == 0.2
    assert captured["kwargs"]["boundary_padding_seconds"] == 0.0
    assert captured["samples"] == 2 * 16000
    assert result.num_speakers == 1
    assert result.clustering == {"estimated": True, "num_speakers": 1}


def test_spleeter_separator_suppresses_boundary_impulses_without_truncating_output() -> (
    None
):
    samples = np.linspace(0.05, 0.25, 4096, dtype=np.float32)
    vocal_stem = samples.copy()
    accompaniment_stem = -0.5 * samples
    vocal_stem[2] = 1200.0
    accompaniment_stem[3] = -900.0
    vocal_stem[-3] = -800.0
    accompaniment_stem[-4] = 700.0
    vocal_stem[-200] = 500.0
    accompaniment_stem[-201] = -600.0

    class FakeSpleeter:
        def process(self, samples, sample_rate):
            assert samples.shape == (2, 4096)
            assert sample_rate == 16000
            stems = (
                SimpleNamespace(data=np.stack([vocal_stem, vocal_stem])),
                SimpleNamespace(
                    data=np.stack([accompaniment_stem, accompaniment_stem])
                ),
            )
            return SimpleNamespace(stems=stems, sample_rate=16000)

    separator = object.__new__(SpleeterSeparator)
    separator._separator = FakeSpleeter()

    vocals, accompaniment = separator.separate(samples, sample_rate=16000)

    guard = round(SpleeterSeparator._BOUNDARY_TRANSIENT_SECONDS * 16000)
    assert guard == 512
    assert vocals.shape == samples.shape
    assert accompaniment.shape == samples.shape
    assert vocals.dtype == accompaniment.dtype == np.float32
    assert vocals[2] == 0.0
    assert accompaniment[3] == 0.0
    assert vocals[-3] == 0.0
    assert accompaniment[-4] == 0.0
    assert vocals[-200] == 0.0
    assert accompaniment[-201] == 0.0
    assert vocals[guard // 4] == samples[guard // 4]
    assert accompaniment[guard // 4] == -0.5 * samples[guard // 4]
    assert vocals[-guard // 4] == samples[-guard // 4]
    assert vocals[-100] == samples[-100]
    np.testing.assert_array_equal(vocals[guard:-guard], samples[guard:-guard])
    np.testing.assert_array_equal(
        accompaniment[guard:-guard],
        -0.5 * samples[guard:-guard],
    )


def test_spleeter_separator_preserves_a_real_onset_at_sample_zero() -> None:
    samples = np.linspace(0.05, 0.25, 4096, dtype=np.float32)
    vocal_stem = samples.copy()
    accompaniment_stem = -0.5 * samples

    class FakeSpleeter:
        def process(self, samples, sample_rate):
            stems = (
                SimpleNamespace(data=np.stack([vocal_stem, vocal_stem])),
                SimpleNamespace(
                    data=np.stack([accompaniment_stem, accompaniment_stem])
                ),
            )
            return SimpleNamespace(stems=stems, sample_rate=16000)

    separator = object.__new__(SpleeterSeparator)
    separator._separator = FakeSpleeter()

    vocals, accompaniment = separator.separate(samples, sample_rate=16000)

    np.testing.assert_array_equal(vocals, samples)
    np.testing.assert_array_equal(accompaniment, -0.5 * samples)
