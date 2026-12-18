from __future__ import annotations

import pytest

from bvr.evaluation import (
    DiarizationTurn,
    diarization_metrics,
    parse_rttm,
    timeline_to_turns,
)


def test_rttm_timeline_and_der_jer(tmp_path) -> None:
    rttm = tmp_path / "reference.rttm"
    rttm.write_text(
        "SPEAKER file 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER file 1 1.0 1.0 <NA> <NA> B <NA> <NA>\n",
        encoding="utf-8-sig",
    )
    reference = parse_rttm(rttm)
    swapped = [
        DiarizationTurn(0.0, 1.0, "hyp-B"),
        DiarizationTurn(1.0, 2.0, "hyp-A"),
    ]
    perfect = diarization_metrics(reference, swapped, step=0.01)
    assert perfect.der == pytest.approx(0.0)
    assert perfect.jer == pytest.approx(0.0)

    missing = diarization_metrics(reference, swapped[:1], step=0.01)
    assert missing.der == pytest.approx(0.5, abs=0.01)
    assert missing.jer == pytest.approx(0.5, abs=0.01)

    project = {
        "tracks": [
            {
                "track_id": "speech.speaker_01",
                "kind": "speech",
                "clips": [{"start_ms": 0, "end_ms": 1000}],
            }
        ]
    }
    assert timeline_to_turns(project) == [
        DiarizationTurn(0.0, 1.0, "speech.speaker_01")
    ]


def test_jer_scores_a_split_identity_against_one_reference_speaker() -> None:
    reference = [DiarizationTurn(0, 4, "one")]
    split = [DiarizationTurn(0, 2, "first"), DiarizationTurn(2, 4, "second")]
    scores = diarization_metrics(reference, split)
    assert scores.jer == pytest.approx(0.5)
    assert scores.confusion_rate == pytest.approx(0.5)
    assert scores.false_alarm_rate == 0
    assert scores.speaker_count_error == 1
    assert scores.speaker_count_exact is False
    assert scores.track_purity == pytest.approx(1.0)
    assert scores.track_completeness == pytest.approx(0.5)


def test_diarization_metrics_exposes_merged_track_and_count_error() -> None:
    reference = [
        DiarizationTurn(0, 2, "first"),
        DiarizationTurn(2, 4, "second"),
    ]
    merged = [DiarizationTurn(0, 4, "one-track")]
    scores = diarization_metrics(reference, merged)
    perfect = diarization_metrics(
        reference,
        [
            DiarizationTurn(0, 2, "x"),
            DiarizationTurn(2, 4, "y"),
        ],
    )

    assert scores.hypothesis_speaker_count == 1
    assert scores.speaker_count_error == 1
    assert scores.speaker_count_exact is False
    assert scores.confusion_rate == pytest.approx(0.5)
    assert scores.track_purity == pytest.approx(0.5)
    assert scores.track_completeness == pytest.approx(1.0)
    assert perfect.speaker_count_exact is True
    assert perfect.track_purity == pytest.approx(1.0)
    assert perfect.track_completeness == pytest.approx(1.0)


def test_jer_uses_best_jaccard_match_independently_of_der() -> None:
    reference = [DiarizationTurn(0, 2, "one")]
    hypothesis = [DiarizationTurn(0, 10, "long"), DiarizationTurn(0, 1, "short")]
    scores = diarization_metrics(reference, hypothesis)
    assert scores.jer == pytest.approx(0.5)
    assert scores.confusion_rate == 0
    assert scores.false_alarm_rate == pytest.approx(4.5)


def test_jer_only_counts_reference_speakers_with_scored_activity() -> None:
    first = DiarizationTurn(0, 3, "first")
    second = DiarizationTurn(1, 2, "second")
    third = DiarizationTurn(4, 4.1, "third")
    scores = diarization_metrics(
        [first, second, third], [first], collar=0.1, ignore_overlap=True
    )
    assert scores.reference_speaker_count == 3
    assert scores.der == scores.jer == 0


@pytest.mark.parametrize(
    ("reference", "hypothesis", "collar", "expected_jer"),
    [
        ([], [], 0, 0),
        ([DiarizationTurn(0, 1, "ref")], [], 0, 1),
        ([], [DiarizationTurn(0, 1, "hyp")], 0, 1),
        ([DiarizationTurn(0, 1, "ref")], [DiarizationTurn(0, 1, "hyp")], 0.5, 0),
    ],
)
def test_jer_when_reference_or_hypothesis_has_no_scored_speech(
    reference, hypothesis, collar, expected_jer
) -> None:
    assert diarization_metrics(reference, hypothesis, collar=collar).jer == expected_jer


def test_frame_center_boundaries_collars_and_duplicate_turns() -> None:
    first = DiarizationTurn(0.5, 4.5, "first")
    other = DiarizationTurn(4.5, 8.5, "second")
    predicted = [DiarizationTurn(0, 4, "one"), DiarizationTurn(4, 8, "two")]
    scores = diarization_metrics([first, first, other], predicted, step=1)
    assert scores.der == scores.jer == 0
    scores = diarization_metrics([first, first, other], [], step=1, collar=2)
    assert scores.der == scores.jer == 0


def test_diarization_metrics_can_mask_unknown_annotator_spans() -> None:
    reference = [
        DiarizationTurn(0.0, 1.0, "A"),
        DiarizationTurn(1.0, 2.0, "B"),
    ]
    hypothesis = [
        DiarizationTurn(0.0, 1.0, "speaker_0"),
        DiarizationTurn(1.0, 3.0, "speaker_1"),
    ]

    unmasked = diarization_metrics(reference, hypothesis, collar=0.0)
    masked = diarization_metrics(
        reference,
        hypothesis,
        collar=0.0,
        ignored_intervals=[(2.0, 3.0)],
    )

    assert unmasked.der == pytest.approx(0.5)
    assert masked.der == pytest.approx(0.0)
    assert masked.jer == pytest.approx(0.0)
    assert masked.track_completeness == pytest.approx(1.0)
