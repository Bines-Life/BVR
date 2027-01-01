"""校准与声纹评测在加载模型之前核对清单及真实录音路径。"""

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import cli
from bvr.cli._trials import calibration_trials
from bvr.evaluation import load_trial_list
from bvr.types import AnalysisStatus


@pytest.fixture
def no_models(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("清单或音频路径无效时不能初始化引擎")

    monkeypatch.setattr("bvr.cli.common.VoiceprintEngine", forbidden)
    monkeypatch.setattr(cli, "VoiceprintEngine", forbidden)
    (tmp_path / "a.wav").touch()
    (tmp_path / "b.wav").touch()


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("file_a,file_b,same,same\na.wav,b.wav,1,0\n", 1),
        ("file_a,file_b,same,tag,tag\n", 1),
        ("file_a,file_b,same,\n", 1),
        ("file_a,file_b\n", 1),
        ("file_a,same,file_b\na.wav,true\n", 2),
        ("file_a,file_b,same\na.wav,b.wav,0,1\n", 2),
        ("file_a,file_b,same\na.wav,a.wav,yes\nfile_a,file_b,same\n", 3),
        ('file_a,file_b,same\na.wav,"b.wav,1\n', 2),
        ("file_a,file_b,same\na.wav,a.wav,yes\nb.wav,a.wav,typo\n", 3),
        ("file_a,file_b,same\na.wav,a.wav,1\na.wav,,0\n", 3),
        ("file_a,file_b,same\na.wav,b.wav\x00.wav,1\n", 2),
    ],
)
def test_calibration_reports_the_invalid_record_before_inference(
    tmp_path, no_models, capsys, text, line
):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text(text, encoding="utf-8-sig")
    assert cli.main(["calibrate", str(pairs), "--json", "--offline"]) == 1
    result = capsys.readouterr()
    assert not result.out and f"第 {line} 行" in result.err


@pytest.mark.parametrize(
    "audio",
    [
        "a.wav/",
        "a.wav/.",
        "a.wav/../b.wav",
        "missing/../b.wav",
        "missing.wav",
        "alias.wav",
    ],
)
def test_invalid_recording_is_not_a_quality_rejection(
    tmp_path, no_models, capsys, audio
):
    if audio == "alias.wav":
        (tmp_path / audio).symlink_to("missing/../b.wav")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text(
        f"file_a,file_b,same\na.wav,a.wav,1\na.wav,{audio},0\n", encoding="utf-8"
    )
    _check_both(pairs, capsys)


def _check_both(pairs, capsys):
    report = pairs.parent / "report.json"
    gallery = pairs.parent / "gallery.db"
    for argv in (
        ["calibrate", str(pairs), "--gallery", str(gallery)],
        [
            "evaluate",
            "speaker",
            str(pairs),
            "--root",
            str(pairs.parent),
            "--allow-rejections",
            "--out",
            str(report),
        ],
    ):
        assert cli.main([*argv, "--json", "--offline"]) == 1
        output = capsys.readouterr()
        assert not output.out and "Traceback" not in output.err
    assert not gallery.exists() and not report.exists()


@pytest.mark.parametrize("body", ["", "a.wav,a.wav,1", "a.wav,b.wav,0"])
def test_a_single_class_cannot_be_scored(tmp_path, no_models, capsys, body):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("file_a,file_b,same\n" + body, encoding="utf-8")
    _check_both(pairs, capsys)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires named pipes")
def test_non_regular_recording_is_rejected(tmp_path, no_models, capsys):
    os.mkfifo(tmp_path / "pipe.wav")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("file_a,file_b,same\na.wav,a.wav,1\na.wav,pipe.wav,0\n")
    _check_both(pairs, capsys)


def test_manifest_paths_and_parameters_are_checked_before_loading(
    tmp_path, no_models, capsys
):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("file_a,file_b,same\na.wav,a.wav,1\na.wav,b.wav,0\n")
    for cmd, option in [
        (["calibrate"], "--target-far"),
        (["evaluate", "speaker"], "--p-target"),
    ]:
        for invalid in (str(pairs) + "/.", str(tmp_path / "a.wav" / ".." / pairs.name)):
            assert cli.main([*cmd, invalid, "--offline"]) == 1
        extra = [] if cmd == ["calibrate"] else ["--root", str(tmp_path)]
        assert cli.main([*cmd, str(pairs), *extra, option, "nan", "--offline"]) == 1
    assert not capsys.readouterr().out


def test_trial_csv_preserves_multiline_quoted_paths_before_file_checks(tmp_path):
    # Windows 不能创建含换行和双引号的文件，两个解析器仍须保留字段原文。
    name = ' 音频,\r\n"B".wav '
    manifest = tmp_path / "quoted.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(
            [
                ("file_a", "file_b", "same"),
                (name, "a.wav", "no"),
                ("b.wav", name, "yes"),
            ]
        )
    root = tmp_path.resolve()
    for rows in (
        calibration_trials(manifest),
        load_trial_list(manifest, dataset_root=root),
    ):
        assert [(r.left, r.right, r.same) for r in rows] == [
            (root / name, root / "a.wav", False),
            (root / "b.wav", root / name, True),
        ]


@pytest.mark.parametrize(
    "name", [" 音频, B.wav"] + ([] if os.name == "nt" else [' a,\n"B".wav'])
)
def test_calibration_and_evaluation_keep_their_own_relative_paths(
    tmp_path, monkeypatch, capsys, name
):
    folder = tmp_path / "recordings"
    child = folder / "inner"
    child.mkdir(parents=True)
    first, second = folder / "a.wav", folder / name
    first.touch()
    second.touch()
    (folder / "alias").symlink_to(child, target_is_directory=True)
    (folder / "another.wav").symlink_to(first)
    rows = [
        ("alias/../a.wav", "another.wav", "yes"),
        ("a.wav", second.name, "False"),
        (second.name, second.name, "1"),
    ]
    physical = folder / "calibration.data"
    with physical.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["same", "memo", "file_b", "file_a"])
        for left, right, label in rows:
            writer.writerow([label, "note, note", right, left])
    manifest = tmp_path / "pairs.csv"
    manifest.symlink_to(physical)
    text = tmp_path / "other.data"
    with text.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(
            [["left", "right", "same"], *rows, ["missing.wav", "a.wav", "0"]]
        )
    trials = tmp_path / "trials.csv"
    trials.symlink_to(text)
    seen = []

    class Engine:
        def __init__(self, *a, **kw):
            pass

        def _analyze_internal(self, source):
            seen.append(source)
            assert source in (first.resolve(), second.resolve())
            return SimpleNamespace(
                report=SimpleNamespace(status=AnalysisStatus.READY),
                embedding=np.array(
                    [source == first.resolve(), source == second.resolve()],
                    dtype=np.float32,
                ),
            )

    monkeypatch.setattr("bvr.cli.common.VoiceprintEngine", Engine)
    monkeypatch.setattr(cli, "VoiceprintEngine", Engine)
    monkeypatch.chdir(tmp_path)
    for args in (
        ["calibrate", manifest.name],
        ["evaluate", "speaker", trials.name, "--root", folder.name, "--limit", "3"],
    ):
        seen.clear()
        assert cli.main([*args, "--offline", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["pairs"] == 3 and result["positives"] == 2
        assert result["auc"] == 1.0 and result["eer"] == 0.0
        assert seen == [first.resolve(), second.resolve()]
        if "trials" in result:
            assert Path(result["trials"][0]["left"]) == Path(folder.name) / rows[0][0]


@pytest.mark.parametrize(
    "text",
    [
        "-1e-999",
        "1e-999",
        "1.00000000000000001",
        "0.99999999999999999",
        "1e-999999999999999999999",
    ],
)
def test_probability_rounded_to_an_endpoint_fails_before_inference(
    tmp_path, no_models, capsys, text
):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("file_a,file_b,same\na.wav,a.wav,1\na.wav,b.wav,0\n")
    for args in (
        ["calibrate", str(pairs), f"--target-far={text}"],
        [
            "evaluate",
            "speaker",
            str(pairs),
            "--root",
            str(tmp_path),
            f"--p-target={text}",
        ],
    ):
        with pytest.raises(SystemExit) as error:
            cli.main([*args, "--offline"])
        assert error.value.code == 2
        assert not capsys.readouterr().out


def test_recording_must_be_readable_before_inference(tmp_path, no_models, capsys):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("file_a,file_b,same\na.wav,a.wav,1\na.wav,b.wav,0\n")
    path = tmp_path / "b.wav"
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("host can read chmod 000")
        _check_both(pairs, capsys)
    finally:
        path.chmod(0o600)


@pytest.mark.parametrize("replacement", ["regular", "fifo"])
def test_preflight_open_cannot_block_or_follow_a_substitution(
    tmp_path, no_models, capsys, monkeypatch, replacement
):
    if replacement == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("requires named pipes")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("file_a,file_b,same\na.wav,a.wav,1\na.wav,b.wav,0\n")
    target = (tmp_path / "b.wav").resolve()
    original = os.open
    seen = []

    def substitute(path, flags, *args, **kwargs):
        if Path(path) == target:
            seen.append(path)
            target.rename(tmp_path / f"old-{len(seen)}")
            if replacement == "fifo":
                assert flags & os.O_NONBLOCK
                os.mkfifo(target)
            else:
                target.touch()
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", substitute)
    _check_both(pairs, capsys)
    assert seen
