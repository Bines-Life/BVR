from __future__ import annotations

import pytest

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
    assert DecompositionConfig().diarization_boundary_padding_seconds == 0.25
    assert (
        DecompositionConfig(diarization_boundary_padding_seconds=0.0)
        .diarization_boundary_padding_seconds
        == 0.0
    )
    with pytest.raises(ValueError, match="diarization_boundary_padding_seconds"):
        DecompositionConfig(diarization_boundary_padding_seconds=-0.1)


def test_cli_exposes_boundary_padding_and_zero_disables_it() -> None:
    parser = build_parser()
    diarize = parser.parse_args(["diarize", "meeting.wav", "--boundary-padding", "0"])
    decompose = parser.parse_args(
        ["decompose", "meeting.wav", "--out", "project"]
    )

    assert diarize.boundary_padding == 0.0
    assert decompose.diarization_boundary_padding == 0.25
