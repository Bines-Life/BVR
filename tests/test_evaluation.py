from __future__ import annotations

import json

import numpy as np
import pytest

from bvr.evaluation import (
    DiarizationTurn,
    SpeakerTrial,
    diarization_metrics,
    evaluate_speaker_trials,
    librimix_manifest,
    load_trial_list,
    min_dcf,
    mix_at_snr,
    parse_rttm,
    permutation_metrics,
    si_sdr,
    timeline_to_turns,
)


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


def test_mix_at_snr_hits_requested_ratio() -> None:
    time = np.arange(16000, dtype=np.float32) / 16000
    source = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    noise = np.random.default_rng(2).standard_normal(16000).astype(np.float32)
    mixture, scaled = mix_at_snr(source, noise, 6.0)
    residual = mixture - source
    measured = 10 * np.log10(np.mean(source**2) / np.mean(residual**2))
    assert measured == pytest.approx(6.0, abs=0.1)
    np.testing.assert_allclose(residual, scaled, atol=1e-5)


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
