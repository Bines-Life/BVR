from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import cli
from bvr.errors import EnrollmentError
from bvr.evaluation import (
    SpeakerTrial,
    evaluate_speaker_trials,
    load_trial_list,
    min_dcf,
)
from bvr.types import AnalysisStatus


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
        "a.wav b.wav 1\na.wav c.wav 1\na.wav d.wav 0\nc.wav d.wav 0\n",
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
        "a.wav b.wav 1\na.wav c.wav 0\nb.wav c.wav 0\n", encoding="utf-8-sig"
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
