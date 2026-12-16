from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr import cli
from bvr.errors import EnrollmentError
from bvr.evaluation import (
    DiarizationTurn,
    SpeakerTrial,
    apply_room_response,
    diarization_metrics,
    discover_room_responses,
    evaluate_speaker_trials,
    librimix_manifest,
    load_room_response,
    load_trial_list,
    min_dcf,
    mix_at_snr,
    parse_rttm,
    permutation_metrics,
    projection_cross_talk_db,
    si_sdr,
    timeline_to_turns,
)
from bvr.types import AnalysisStatus


def test_si_sdr_is_high_for_scaled_reference_and_low_for_noise() -> None:
    time = np.arange(16000, dtype=np.float32) / 16000
    reference = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    assert si_sdr(reference * 0.4, reference) > 50
    noise = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    assert si_sdr(noise, reference) < 0


def test_permutation_metrics_matches_swapped_estimates() -> None:
    time = np.arange(32000, dtype=np.float32) / 16000
    first = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    second = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    mixture = first + second
    score, baseline, improvement, _, _, assignment = permutation_metrics(
        mixture,
        [second * 0.5, first * 0.7],
        [first, second],
        compute_audio_metrics=False,
    )
    assert assignment == (1, 0)
    assert score > baseline
    assert improvement > 10


def test_projection_cross_talk_db_measures_other_speaker_leakage() -> None:
    time = np.arange(16000, dtype=np.float32) / 16000
    first = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    second = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    clean = projection_cross_talk_db([first, second], [first, second], (0, 1))
    leaky = projection_cross_talk_db(
        [first + 0.1 * second, second], [first, second], (0, 1)
    )
    mixture = projection_cross_talk_db(
        [first + second, first + second], [first, second], (0, 1)
    )

    assert clean[0] is not None and clean[0] < -50
    assert clean[1] is not None and clean[1] < -50
    assert leaky[0] == pytest.approx(-20.0, abs=0.5)
    assert leaky[1] is not None and leaky[1] < -50
    assert mixture[0] == pytest.approx(0.0, abs=0.5)
    assert projection_cross_talk_db([first], [first], (0,)) == (None,)


def test_mix_at_snr_hits_requested_ratio() -> None:
    time = np.arange(16000, dtype=np.float32) / 16000
    source = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    noise = np.random.default_rng(2).standard_normal(16000).astype(np.float32)
    mixture, scaled = mix_at_snr(source, noise, 6.0)
    residual = mixture - source
    measured = 10 * np.log10(np.mean(source**2) / np.mean(residual**2))
    assert measured == pytest.approx(6.0, abs=0.1)
    np.testing.assert_allclose(residual, scaled, atol=1e-5)


def test_load_room_response_selects_channel_and_normalizes(tmp_path) -> None:
    path = tmp_path / "stereo-rir.wav"
    stereo = np.array([[1.0, 3.0], [-1.0, -3.0]], dtype=np.float32)
    sf.write(path, stereo, 16000, subtype="FLOAT")

    response = load_room_response(path, channel=1)

    np.testing.assert_allclose(response, [1.0, -1.0], atol=1e-6)
    assert response.dtype == np.float32
    assert float(np.sqrt(np.mean(response**2))) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="声道"):
        load_room_response(path, channel=2)


def test_apply_room_response_retains_full_reverberation_tail() -> None:
    dry = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    response = np.array([1.0, 0.5], dtype=np.float32)

    wet = apply_room_response(dry, response)

    assert len(wet) == len(dry) + len(response) - 1
    np.testing.assert_allclose(wet, [1.0, 0.5, 0.0, 0.0], atol=1e-6)
    with pytest.raises(ValueError, match="能量为零"):
        apply_room_response(dry, np.zeros_like(response))


def test_discover_room_responses_is_sorted_and_validates_directory(tmp_path) -> None:
    for name in ("b.WAV", "a.flac", "notes.txt"):
        (tmp_path / name).write_bytes(b"placeholder")

    assert [path.name for path in discover_room_responses(tmp_path)] == [
        "a.flac",
        "b.WAV",
    ]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="没有"):
        discover_room_responses(empty)
    with pytest.raises(ValueError, match="不存在"):
        discover_room_responses(tmp_path / "missing")


def test_speaker_evaluation_parser_accepts_room_responses() -> None:
    from bvr.cli import build_parser

    args = build_parser().parse_args(
        [
            "evaluate",
            "speaker",
            "trials.txt",
            "--room-responses",
            "rirs",
        ]
    )
    assert args.room_responses == "rirs"


def test_speaker_evaluation_reports_coverage_when_rejections_allowed(
    tmp_path, monkeypatch, capsys
) -> None:
    trial_file = tmp_path / "trials.txt"
    trial_file.write_text(
        "a.wav b.wav 1\n"
        "a.wav c.wav 1\n"
        "a.wav d.wav 0\n"
        "c.wav d.wav 0\n",
        encoding="utf-8",
    )
    vectors = {
        "a.wav": np.array([1.0, 0.0], dtype=np.float32),
        "b.wav": np.array([0.0, 1.0], dtype=np.float32),
        "c.wav": np.array([0.95, 0.05], dtype=np.float32),
        "d.wav": np.array([0.0, 1.0], dtype=np.float32),
    }

    class FakeEngine:
        def __init__(self, config, *, models_dir=None):
            self.config = config

        def _analyze_internal(self, source):
            name = Path(source).name
            if name == "b.wav":
                return SimpleNamespace(
                    report=SimpleNamespace(
                        status=AnalysisStatus.LOW_QUALITY,
                        reason="inconsistent_speaker_windows",
                    ),
                    embedding=None,
                )
            return SimpleNamespace(
                report=SimpleNamespace(
                    status=AnalysisStatus.READY,
                    reason="speech_ready",
                ),
                embedding=vectors[name],
            )

    monkeypatch.setattr(cli, "VoiceprintEngine", FakeEngine)
    output = tmp_path / "report.json"
    base_args = [
        "evaluate",
        "speaker",
        str(trial_file),
        "--root",
        str(tmp_path),
        "--models-dir",
        str(tmp_path),
        "--offline",
        "--out",
        str(output),
    ]
    parser = cli.build_parser()
    with pytest.raises(EnrollmentError, match="trial 音频不可用"):
        cli._cmd_evaluate_speaker(parser.parse_args(base_args))

    args = parser.parse_args([*base_args, "--allow-rejections"])
    assert cli._cmd_evaluate_speaker(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["pairs"] == 3
    assert report["positives"] == 1
    assert report["negatives"] == 2
    assert report["coverage"] == {
        "files_total": 4,
        "files_scored": 3,
        "files_rejected": 1,
        "trials_total": 4,
        "trials_scored": 3,
        "trial_coverage": 0.75,
        "rejected": [
            {
                "file": str((tmp_path / "b.wav").resolve()),
                "reason": "inconsistent_speaker_windows",
            }
        ],
    }
    assert "coverage: files=3/4 trials=3/4" in capsys.readouterr().out


def test_trial_loader_and_eer_min_dcf(tmp_path) -> None:
    trial_file = tmp_path / "trials.txt"
    trial_file.write_text(
        "a.wav b.wav 1\na.wav c.wav 0\nb.wav c.wav 0\n", encoding="utf-8"
    )
    trials = load_trial_list(trial_file, dataset_root=tmp_path)
    assert trials[0] == SpeakerTrial(tmp_path / "a.wav", tmp_path / "b.wav", True)
    scores = {("a.wav", "b.wav"): 0.9, ("a.wav", "c.wav"): 0.1, ("b.wav", "c.wav"): 0.2}
    report = evaluate_speaker_trials(
        trials,
        lambda left, right: scores[(left.name, right.name)],
    )
    assert report.eer == 0
    assert report.min_dcf == 0
    dcf, _ = min_dcf([0.9, 0.1, 0.2], [True, False, False])
    assert dcf == 0


def test_trial_loader_accepts_label_first_case_format(tmp_path) -> None:
    trial_file = tmp_path / "case.txt"
    trial_file.write_text(
        "1 enroll.wav test.wav\n0 enroll.wav other.wav\n", encoding="utf-8"
    )
    trials = load_trial_list(trial_file, dataset_root=tmp_path)
    assert trials[0].same is True
    assert trials[0].left.name == "enroll.wav"
    assert trials[0].right.name == "test.wav"
    assert trials[1].same is False


def test_rttm_timeline_and_der_jer(tmp_path) -> None:
    rttm = tmp_path / "reference.rttm"
    rttm.write_text(
        "SPEAKER file 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER file 1 1.0 1.0 <NA> <NA> B <NA> <NA>\n",
        encoding="utf-8",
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


def test_librimix_manifest_discovers_standard_layout(tmp_path) -> None:
    directory = tmp_path / "wav16k" / "min" / "test"
    for name in ("mix_both", "s1", "s2"):
        (directory / name).mkdir(parents=True)
    for name in ("mix_both", "s1", "s2"):
        (directory / name / "sample.wav").write_bytes(b"placeholder")
    cases = librimix_manifest(tmp_path, subset="test", mode="min")
    assert len(cases) == 1
    assert cases[0].case_id == "sample"
    assert len(cases[0].references) == 2


def test_load_jsonl_manifest_is_serializable(tmp_path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "x",
                "mixture": "mix.wav",
                "references": ["s1.wav", "s2.wav"],
                "overlap_ratio": 0.4,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    from bvr.evaluation import load_separation_manifest

    cases = load_separation_manifest(path)
    assert cases[0].case_id == "x"
    assert cases[0].overlap_ratio == 0.4
