from __future__ import annotations

from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

import bvr.separation as separation_module
from bvr.cli import build_parser
from bvr.decomposer import DecompositionConfig
from bvr.separation import DiarizationSegment, pad_diarization_segments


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
    assert config.min_cluster_silhouette == 0.10
    assert config.cluster_window_seconds == 2.0
    assert config.enforce_extraction_consistency is True
    assert config.enable_crosstalk_gating is True
    assert (
        DecompositionConfig(diarization_boundary_padding_seconds=0.0)
        .diarization_boundary_padding_seconds
        == 0.0
    )
    with pytest.raises(ValueError, match="diarization_boundary_padding_seconds"):
        DecompositionConfig(diarization_boundary_padding_seconds=-0.1)
    with pytest.raises(ValueError, match="speaker_count_mode"):
        DecompositionConfig(speaker_count_mode="fixed")
    with pytest.raises(ValueError, match="cluster_window_seconds"):
        DecompositionConfig(cluster_window_seconds=0.25)
    with pytest.raises(ValueError, match="extraction_consistency_threshold"):
        DecompositionConfig(extraction_consistency_threshold=1.2)


def test_cli_exposes_boundary_padding_and_zero_disables_it() -> None:
    parser = build_parser()
    diarize = parser.parse_args(["diarize", "meeting.wav", "--boundary-padding", "0"])
    decompose = parser.parse_args(
        ["decompose", "meeting.wav", "--out", "project"]
    )

    assert diarize.boundary_padding == 0.0
    assert decompose.diarization_boundary_padding == 0.25
    assert diarize.speaker_count_mode == "adaptive"
    assert decompose.speaker_count_mode == "adaptive"
    assert diarize.cluster_window_seconds == 2.0
    assert decompose.cluster_window_seconds == 2.0
    adaptive = parser.parse_args(
        [
            "decompose",
            "meeting.wav",
            "--out",
            "project",
            "--speaker-count-mode",
            "threshold",
            "--min-cluster-silhouette",
            "0.2",
            "--cluster-window-seconds",
            "1.5",
            "--no-extraction-consistency",
            "--no-crosstalk-gating",
        ]
    )
    assert adaptive.speaker_count_mode == "threshold"
    assert adaptive.min_cluster_silhouette == 0.2
    assert adaptive.cluster_window_seconds == 1.5
    assert adaptive.no_extraction_consistency is True
    assert adaptive.no_crosstalk_gating is True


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
        separation_module.sherpa_onnx,
        "OfflineSpeakerDiarization",
        FakeDiarizer,
    )
    diarizer = separation_module.SherpaDiarizer(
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
        separation_module.DiarizationSegment(
            start=0.75,
            end=2.25,
            speaker=0,
            confidence=0.7,
        ),
    )


def test_adaptive_diarizer_estimates_speaker_count_without_threshold(
    tmp_path, monkeypatch
) -> None:
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")

    class FakeDiarizer:
        sample_rate = 16000

        def __init__(self, config):
            self.config = config

        def process(self, audio):
            # The upstream fast clusterer put every turn in one speaker; the
            # adaptive second pass must recover the two voice patterns.
            segments = [
                SimpleNamespace(start=float(i), end=float(i + 1), speaker=0, confidence=0.4)
                for i in range(4)
            ]
            return SimpleNamespace(
                sort_by_start_time=lambda: segments,
                num_speakers=1,
            )

    class FakeStream:
        def __init__(self):
            self.samples = []

        def accept_waveform(self, sample_rate, waveform):
            self.samples = list(waveform)

        def input_finished(self):
            pass

    class FakeEmbeddingExtractor:
        def __init__(self):
            self.dim = 2

        def create_stream(self):
            return FakeStream()

        def is_ready(self, stream):
            return len(stream.samples) >= 3200

        def compute(self, stream):
            return [1.0, 0.0] if stream.samples[0] > 0 else [0.0, 1.0]

    monkeypatch.setattr(
        separation_module.sherpa_onnx,
        "OfflineSpeakerDiarization",
        FakeDiarizer,
    )
    monkeypatch.setattr(
        separation_module,
        "_build_segment_embedding_extractor",
        lambda *args, **kwargs: FakeEmbeddingExtractor(),
    )
    diarizer = separation_module.SherpaDiarizer(
        segmentation,
        embedding,
        speaker_count_mode="adaptive",
        boundary_padding_seconds=0.0,
        num_threads=1,
    )
    tone = np.sin(np.linspace(0, 2 * np.pi * 220, 16000)).astype(np.float32)
    audio = np.concatenate([tone, -tone, tone, -tone])

    result = diarizer.process(audio)

    assert result.num_speakers == 2
    assert [segment.speaker for segment in result.segments] == [0, 1, 0, 1]
    assert len(result.cluster_centroids) == 2
    assert result.clustering is not None
    assert result.clustering["estimated"] is True
    assert result.clustering["num_speakers"] == 2
    assert result.clustering["input_speakers"] == 1
    assert all(-1.0 <= segment.confidence <= 1.0 for segment in result.segments)


def test_adaptive_diarizer_falls_back_when_segment_embeddings_are_unavailable(
    tmp_path, monkeypatch
) -> None:
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")

    class FakeDiarizer:
        sample_rate = 16000

        def __init__(self, config):
            pass

        def process(self, audio):
            segments = [
                SimpleNamespace(start=0.0, end=0.5, speaker=0, confidence=0.8),
                SimpleNamespace(start=1.0, end=1.5, speaker=1, confidence=0.7),
            ]
            return SimpleNamespace(
                sort_by_start_time=lambda: segments,
                num_speakers=2,
            )

    class FakeEmbeddingExtractor:
        def __init__(self):
            self.dim = 2

        def create_stream(self):
            return SimpleNamespace(
                accept_waveform=lambda *args: None,
                input_finished=lambda: None,
            )

        def is_ready(self, stream):
            return False

    monkeypatch.setattr(
        separation_module.sherpa_onnx,
        "OfflineSpeakerDiarization",
        FakeDiarizer,
    )
    monkeypatch.setattr(
        separation_module,
        "_build_segment_embedding_extractor",
        lambda *args, **kwargs: FakeEmbeddingExtractor(),
    )
    diarizer = separation_module.SherpaDiarizer(
        segmentation, embedding, boundary_padding_seconds=0.0
    )
    audio = np.sin(np.linspace(0, 100, 2 * 16000)).astype(np.float32)

    result = diarizer.process(audio)

    assert result.num_speakers == 2
    assert [segment.speaker for segment in result.segments] == [0, 1]
    assert result.clustering is not None
    assert result.clustering["fallback_reason"] == "insufficient_embeddings"


def test_adaptive_cluster_resplits_one_long_underclustered_turn() -> None:
    class FakeStream:
        def __init__(self):
            self.samples = []

        def accept_waveform(self, sample_rate, waveform):
            self.samples = list(waveform)

        def input_finished(self):
            pass

    class FakeEmbeddingExtractor:
        def create_stream(self):
            return FakeStream()

        def is_ready(self, stream):
            return len(stream.samples) >= 3200

        def compute(self, stream):
            return [1.0, 0.0] if stream.samples[0] > 0 else [0.0, 1.0]

    diarizer = object.__new__(separation_module.SherpaDiarizer)
    diarizer.sample_rate = 16000
    diarizer.cluster_window_seconds = 2.0
    diarizer._segment_embedder = FakeEmbeddingExtractor()
    diarizer._embedding_lock = RLock()
    diarizer.max_speakers = 4
    diarizer.min_cluster_silhouette = 0.10
    diarizer.min_cluster_weight_ratio = 0.05
    tone = np.cos(np.linspace(0, 2 * np.pi * 220, 32000)).astype(np.float32)
    audio = np.concatenate([tone, -tone])

    rows, count, centroids, summary = diarizer._adaptive_cluster(
        audio,
        (DiarizationSegment(0.0, 4.0, 0),),
        1,
    )

    assert count == 2
    assert len(centroids) == 2
    assert [(row.start, row.end, row.speaker) for row in rows] == [
        (0.0, 2.0, 0),
        (2.0, 4.0, 1),
    ]
    assert summary["embedding_units"] == 2
    assert summary["input_speakers"] == 1
