"""评测输入必须保持只读。无版本标识的报告仅发布到新文件。"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr.cli import evaluate, main
from bvr.timeline import TrackKind


def _rttm(path):
    path.write_text("SPEAKER demo 1 0.0 1.5 <NA> <NA> A <NA> <NA>\n", encoding="utf-8")
    return [
        "evaluate",
        "diarization",
        "--reference",
        str(path),
        "--hypothesis",
        str(path),
        "--json",
    ]


def test_rttm_evaluation_never_modifies_annotations_or_existing_reports(
    tmp_path, capsys
):
    source = tmp_path / "人工.rttm"
    args = _rttm(source)
    original = source.read_bytes()
    target = tmp_path / "新目录" / "评测.json"
    assert main(args) == 0
    metrics = json.loads(capsys.readouterr().out)
    assert list(tmp_path.iterdir()) == [source]
    assert main([*args, "--out", str(source)]) == 1
    assert not capsys.readouterr().out
    assert source.read_bytes() == original
    assert main([*args, "--out", str(target)]) == 0
    assert (
        json.loads(target.read_text(encoding="utf-8"))
        == metrics
        == json.loads(capsys.readouterr().out)
    )
    old = target.stat()
    assert main([*args, "--out", str(target)]) == 1
    assert not capsys.readouterr().out
    assert (
        os.path.samestat(old, target.stat())
        and target.stat().st_mtime_ns == old.st_mtime_ns
    )


@pytest.mark.parametrize(
    ("cmd", "loader"),
    [
        (["stems", "p", "--references", "voice.wav"], "evaluate_project_stems"),
        (["diarization", "--reference", "ref", "--timeline", "p"], "parse_rttm"),
        (["speaker", "trials", "--offline"], "load_trial_list"),
        (["separation", "--manifest", "m", "--offline"], "load_separation_manifest"),
        (["separation", "--librimix-root", "root", "--offline"], "librimix_manifest"),
    ],
)
def test_collisions_before_reading_models_or_creating_directories(
    cmd, loader, tmp_path, monkeypatch, capsys
):
    def never(*a, **kw):
        pytest.fail("应在读取输入和加载模型前检查 --out")

    monkeypatch.setattr(evaluate, loader, never)
    existing = tmp_path / "recording.wav"
    existing.write_bytes(b"original")
    alias = tmp_path / "alias"
    os.link(existing, alias)
    for target in [
        str(existing),
        str(alias),
        str(tmp_path),
        "",
        str(tmp_path / "new") + "/.",
        str(tmp_path / "new") + "/",
        str(tmp_path / "missing" / ".." / "new"),
    ]:
        assert main(["evaluate", *cmd, "--out", target]) == 1
        assert not capsys.readouterr().out
        assert existing.read_bytes() == alias.read_bytes() == b"original"
        assert set(tmp_path.iterdir()) == {existing, alias}


def test_evaluation_paths_keep_user_link_targets(tmp_path, capsys):
    args = _rttm(tmp_path / "ref.rttm")
    target = tmp_path / "report.json"
    alias = tmp_path / "link"
    try:
        alias.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert main([*args, "--out", str(alias)]) == 1
    assert alias.is_symlink() and not target.exists()
    target.write_bytes(b"private")
    assert main([*args, "--out", str(alias)]) == 1
    assert alias.is_symlink() and target.read_bytes() == b"private"
    assert not capsys.readouterr().out


def test_report_reservation_is_rechecked_after_scoring(tmp_path, monkeypatch, capsys):
    args = _rttm(tmp_path / "ref.rttm")
    target = tmp_path / "report.json"
    metrics = evaluate.diarization_metrics

    def score(*a, **kw):
        value = metrics(*a, **kw)
        target.write_bytes(b"won by another publisher")
        return value

    monkeypatch.setattr(evaluate, "diarization_metrics", score)
    assert main([*args, "--out", str(target)]) == 1
    assert not capsys.readouterr().out
    assert target.read_bytes() == b"won by another publisher"
    assert sorted(t.name for t in tmp_path.iterdir()) == ["ref.rttm", "report.json"]


def test_case_identifiers_are_not_file_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    t = np.arange(16000) / 16000
    sf.write("voice.wav", 0.3 * np.sin(2 * np.pi * 208 * t), 16000)
    sf.write(
        "mix.wav",
        0.3 * np.sin(2 * np.pi * 208 * t) + 0.2 * np.cos(2 * np.pi * 716 * t),
        16000,
    )
    ids = [
        str(tmp_path / "external"),
        "../outside",
        "D:\\example",
        "nested/voice",
        "记录 1",
        "重复",
        "重复",
    ]
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"id": k, "mixture": "mix.wav", "references": ["voice.wav"]})
            + "\n"
            for k in ids
        ),
        encoding="utf-8",
    )
    destinations = []

    class _Fake:
        def __init__(self, *a, **kw):
            pass

        def decompose(self, source, output):
            # 只在受控的临时目录内模拟写出，旧实现也不能创建外部文件。
            assert output.name == "project"
            assert output.parent.name.startswith("bvr-eval-")
            assert all(not other.exists() for other in destinations)
            destinations.append(output)
            output.mkdir()
            (output / "speech.wav").write_bytes(Path("voice.wav").read_bytes())
            return SimpleNamespace(
                tracks=[SimpleNamespace(file="speech.wav", kind=TrackKind.SPEECH)]
            )

    monkeypatch.setattr(evaluate, "Decomposer", _Fake)
    result = tmp_path / "results.json"
    args = [
        "evaluate",
        "separation",
        "--manifest",
        str(manifest),
        "--no-audio-metrics",
        "--offline",
        "--json",
        "--out",
        str(result),
    ]
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert json.loads(result.read_text(encoding="utf-8")) == payload
    assert len(destinations) == len(ids) and all(not p.exists() for p in destinations)
    assert [c["case_id"] for c in payload["cases"]] == ids
    assert not (tmp_path / "external").exists()
    assert len({c["si_sdr"] for c in payload["cases"]}) == 1


def test_asr_same_version_updates_require_a_valid_output_path(tmp_path, capsys):
    ref, hyp, out = (tmp_path / name for name in ("ref.json", "hyp.json", "out.json"))
    ref.write_text('{"a":"one two"}', encoding="utf-8")
    hyp.write_text('{"utterances":[]}', encoding="utf-8")
    args = [
        "evaluate",
        "asr",
        "--reference",
        str(ref),
        "--hypothesis",
        str(hyp),
        "--out",
    ]
    assert main([*args, str(out)]) == 0
    original = out.read_bytes()
    capsys.readouterr()
    for invalid in (
        "",
        str(out) + "/",
        str(out) + "/.",
        str(tmp_path / "missing" / ".." / out.name),
    ):
        assert main([*args, invalid, "--unit", "char"]) == 1
        assert out.read_bytes() == original
        assert not (tmp_path / "missing").exists()
        assert not capsys.readouterr().out
    assert main([*args, str(out), "--unit", "char"]) == 0
    assert json.loads(out.read_bytes())["unit"] == "char"


def _asr_job(tmp_path):
    ref, hyp, out = (tmp_path / name for name in ("r.json", "h.json", "result.json"))
    ref.write_text('{"a":"one two"}', encoding="utf-8")
    hyp.write_text('{"utterances":[]}', encoding="utf-8")
    return [
        "evaluate",
        "asr",
        "--reference",
        str(ref),
        "--hypothesis",
        str(hyp),
        "--json",
        "--out",
        str(out),
    ], out


@pytest.mark.parametrize("update", [True, False])
def test_asr_only_success_after_the_filesystem_commit(
    tmp_path, monkeypatch, capsys, update
):
    args, out = _asr_job(tmp_path)
    if update:
        assert main(args) == 0
        capsys.readouterr()
    obj, key = (Path, "replace") if update else (os, "link")
    original = getattr(obj, key)

    def late(*a, **kw):
        original(*a, **kw)
        raise OSError("after publication")

    monkeypatch.setattr(obj, key, late)
    assert main([*args, "--unit", "char"]) == 0
    saved = json.loads(out.read_bytes())
    assert saved == json.loads(capsys.readouterr().out) and saved["unit"] == "char"


@pytest.mark.parametrize("update", [True, False])
def test_asr_never_publishes_or_deletes_a_substituted_stage(
    tmp_path, monkeypatch, capsys, update
):
    args, out = _asr_job(tmp_path)
    if update:
        assert main(args) == 0
        original = out.read_bytes()
        capsys.readouterr()
    write = evaluate._write_json
    replacements = []

    def swap(destination, payload):
        write(destination, payload)
        stage = (
            Path(destination)
            if isinstance(destination, (Path, str))
            else Path(destination.name)
        )
        try:
            stage.rename(tmp_path / "moved")
        except PermissionError:
            pytest.skip("OS prevents replacing an open handle")
        stage.write_bytes(b"private data")
        replacements.append(stage)

    monkeypatch.setattr(evaluate, "_write_json", swap)
    assert main([*args, "--unit", "char"]) == 1
    assert not capsys.readouterr().out
    assert replacements and replacements[0].read_bytes() == b"private data"
    if update:
        assert out.read_bytes() == original
    else:
        assert not out.exists()
