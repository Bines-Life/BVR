"""RTTM 新建发布、路径冲突和可逆 URI。"""

import errno
import json
import ntpath
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pytest
import soundfile as sf

from bvr.cli import _output, diarize, main
from bvr.cli._output import NewOutput
from bvr.diarization_types import DiarizationResult, DiarizationSegment
from bvr.evaluation import parse_rttm


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "录音 100%.wav"
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    return path


def _diarize(audio, output):
    return main(["diarize", str(audio), "--rttm", str(output), "--json", "--offline"])


def _forbidden(*args, **kwargs):
    pytest.fail("无效输入输出不应加载或下载模型")


@pytest.fixture
def fake(monkeypatch):
    paths = SimpleNamespace(
        pyannote_segmentation="unused", speaker_model=lambda name: ("unused",)
    )
    monkeypatch.setattr(diarize, "ensure_models", lambda *a, **kw: paths)
    model = SimpleNamespace(
        sample_rate=16000,
        process=lambda *a: DiarizationResult((DiarizationSegment(0.1, 0.7, 2),), 1),
    )
    monkeypatch.setattr(diarize, "SherpaDiarizer", lambda *a, **kw: model)
    return model


def test_refuse_existing_files_and_invalid_paths_before_models(
    source, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(diarize, "ensure_models", _forbidden)
    empty, manual = tmp_path / "empty", tmp_path / "true.rttm"
    empty.touch()
    manual.write_bytes(b"SPEAKER truth 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n")
    before = {p: p.read_bytes() for p in (empty, manual, source)}
    for output in (
        source,
        empty,
        manual,
        tmp_path,
        "",
        str(tmp_path / "new") + "/",
        str(tmp_path / "new") + "/.",
        tmp_path / "missing/../result",
        source / "../result",
        tmp_path / "bad\0file",
        "~bvr-no-such-user-7/target",
    ):
        assert _diarize(source, output) == 1
    for suffix in ("/", "/.", "\0"):
        assert _diarize(str(source) + suffix, tmp_path / "new") == 1
    assert set(tmp_path.iterdir()) == set(before)
    for path, data in before.items():
        assert path.read_bytes() == data
    assert not capsys.readouterr().out


def test_named_home_must_exist_before_creating_output_dirs(
    source, tmp_path, monkeypatch
):
    # Windows 的 expanduser 可能根据当前用户推算另一用户的路径，即使目录不存在。
    home = tmp_path / "home"
    home.mkdir()
    missing = tmp_path / "unknown"
    homes = {"~": home, "~known": home, "~missing": missing, "~file": source}
    original = Path.expanduser

    def expand(path):
        if path.parts and path.parts[0] in homes:
            return homes[path.parts[0]].joinpath(*path.parts[1:])
        return original(path)

    monkeypatch.setattr(Path, "expanduser", expand)
    monkeypatch.setattr(diarize, "ensure_models", _forbidden)
    for prefix in ("~missing", "~file"):
        assert _diarize(source, f"{prefix}/new/out.rttm") == 1
    for bare in ("~", "~known", "~missing"):
        with pytest.raises(ValueError):
            _output.output_paths(bare)
    assert not missing.exists()

    for prefix in ("~", "~known"):
        out = NewOutput(f"{prefix}/new/{prefix}.rttm")
        out.write_text("ok")
        assert (home / "new" / f"{prefix}.rttm").read_text() == "ok"
    literal = tmp_path / "~missing" / "literal.rttm"
    NewOutput(literal).write_text("ok")
    assert literal.read_text() == "ok"


def test_windows_usernames_cannot_expand_to_parent_or_drive(tmp_path, monkeypatch):
    # 无效用户名可能指向一个已存在的父目录，不能仅靠 is_dir() 判断。
    monkeypatch.setattr(
        _output, "os", SimpleNamespace(name="nt", path=ntpath, fspath=os.fspath)
    )
    monkeypatch.setattr(Path, "expanduser", lambda path: tmp_path)
    for prefix in (
        "~.",
        "~..",
        "~...",
        "~. ",
        "~Alice.",
        "~Alice ",
        "~C:",
        "~C:Alice",
        "~Alice/C:",
        "~/folder/D:sub",
    ):
        with pytest.raises(ValueError):
            _output.output_paths(f"{prefix}/out.rttm")


def test_refuse_existing_aliases(source, tmp_path, monkeypatch):
    monkeypatch.setattr(diarize, "ensure_models", _forbidden)
    original = source.read_bytes()
    hard, soft, dangling = (tmp_path / name for name in ("hard", "soft", "broken"))
    hard.hardlink_to(source)
    soft.symlink_to(source)
    dangling.symlink_to("missing")
    for output in (hard, soft, dangling):
        assert _diarize(source, output) == 1
    assert source.read_bytes() == original
    assert soft.is_symlink() and dangling.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_uri_and_parse_round_trip(source, tmp_path, fake, capsys):
    physical = tmp_path / "real/sub"
    physical.mkdir(parents=True)
    alias = tmp_path / "link"
    alias.symlink_to(physical, target_is_directory=True)
    request = alias / "../new/test.rttm"
    assert _diarize(source, request) == 0
    target = physical.parent / "new/test.rttm"
    assert not (tmp_path / "new").exists()
    fields = target.read_text(encoding="utf-8").split()
    assert fields == [
        "SPEAKER",
        "录音%20100%25",
        "1",
        "0.100",
        "0.600",
        "<NA>",
        "<NA>",
        "speaker_02",
        "<NA>",
        "<NA>",
    ]
    assert unquote(fields[1]) == source.stem
    (row,) = parse_rttm(target)
    assert (row.start, row.end, row.speaker) == (0.1, 0.7, "speaker_02")
    assert json.loads(capsys.readouterr().out)["speakers"] == 1
    assert _diarize(source, request) == 1
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "stem", ["ordinary-A", "甲\nSPEAKER\t\r秒", "甲\u3000%20\u2028乙"]
)
def test_uri_preserves_existing_fields_and_escapes_line_breaks(stem):
    uri = diarize._uri(stem)
    assert uri.split() == [uri]
    assert unquote(uri) == stem
    if stem == "ordinary-A":
        assert uri == stem


def test_empty_rttm_is_a_real_new_file(source, tmp_path, fake):
    target = tmp_path / "sub/empty.rttm"
    fake.process = lambda *a: DiarizationResult((), 0)
    assert _diarize(source, target) == 0
    assert target.read_bytes() == b""
    assert list(target.parent.iterdir()) == [target]
    assert _diarize(source, target) == 1


@pytest.mark.parametrize("failure", ["competing_writer", "links_disabled"])
def test_atomic_link_failure_leaves_no_partial_file(
    source, tmp_path, fake, capsys, monkeypatch, failure
):
    target = tmp_path / "result.rttm"
    real_link = os.link

    def race(staged, output):
        assert Path(staged).read_bytes().startswith(b"SPEAKER")
        if failure == "links_disabled":
            raise OSError(errno.EPERM, "unsupported")
        Path(output).write_bytes(b"private")
        real_link(staged, output)

    monkeypatch.setattr(os, "link", race)
    assert _diarize(source, target) == 1
    io = capsys.readouterr()
    assert not io.out
    if failure == "links_disabled":
        assert "硬链接" in io.err
        assert not target.exists()
    else:
        assert target.read_bytes() == b"private"
    assert not list(tmp_path.glob(".bvr-*"))


@pytest.mark.parametrize("swap", ["alias", "directory"])
def test_changed_parent_is_not_a_new_destination(source, tmp_path, fake, capsys, swap):
    parent, alias, other = (tmp_path / n for n in ("parent", "link", "other"))
    parent.mkdir()
    alias.symlink_to(parent, target_is_directory=True)
    process = fake.process

    def swap_during_analysis(*args):
        if swap == "alias":
            other.mkdir()
            alias.unlink()
            alias.symlink_to(other, target_is_directory=True)
        else:
            parent.rename(other)
            parent.mkdir()
        return process(*args)

    fake.process = swap_during_analysis
    assert _diarize(source, alias / "new/test.rttm") == 1
    assert not capsys.readouterr().out
    assert list(parent.iterdir()) == list(other.iterdir()) == []


def test_encoding_error_disposes_only_our_staging_file(tmp_path):
    output = NewOutput(tmp_path / "new")
    with pytest.raises(UnicodeEncodeError):
        output.write_text("bad\ud800")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["unlink", "late_link", "both"])
def test_published_output_is_success_even_when_cleanup_fails(
    source, tmp_path, fake, monkeypatch, capsys, caplog, failure
):
    target = tmp_path / "result.rttm"
    link, unlink = os.link, Path.unlink

    def late_error(stage, output):
        link(stage, output)
        raise OSError("late link error")

    def denied(stage, *args, **kwargs):
        if stage.name.startswith(".bvr-"):
            raise PermissionError("cannot remove")
        return unlink(stage, *args, **kwargs)

    if failure != "unlink":
        monkeypatch.setattr(os, "link", late_error)
    if failure != "late_link":
        monkeypatch.setattr(Path, "unlink", denied)
    assert _diarize(source, target) == 0
    assert json.loads(capsys.readouterr().out)["speakers"] == 1
    assert parse_rttm(target)[0].speaker == "speaker_02"
    if failure == "late_link":
        assert not list(tmp_path.glob(".bvr-*"))
    else:
        (temp,) = tmp_path.glob(".bvr-*")
        assert temp.samefile(target)
        assert temp.name in caplog.text


def test_staging_file_replaced_while_writing_is_left_alone(tmp_path, monkeypatch):
    output = NewOutput(tmp_path / "report")
    original = output._check_parent
    moved = tmp_path / "moved"

    def swap_after_write():
        original()
        for staged in tmp_path.glob(".bvr-*"):
            staged.rename(moved)
            staged.write_text("private")

    monkeypatch.setattr(output, "_check_parent", swap_after_write)
    with pytest.raises(ValueError, match="临时输出文件已更改"):
        output.write_text("new")
    assert moved.read_text() == "new"
    assert not (tmp_path / "report").exists()
    (private,) = tmp_path.glob(".bvr-*")
    assert private.read_text() == "private"


@pytest.mark.integration
def test_real_diarize_rttm_rejects_input_and_round_trips(tmp_path, capsys):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("需要本地日志模型与 BVR_ASR_TEST_WAV")
    source = tmp_path / "真实 100%20.wav"
    shutil.copyfile(os.environ["BVR_ASR_TEST_WAV"], source)
    original = source.read_bytes()
    assert _diarize(source, source) == 1
    assert not capsys.readouterr().out
    target = tmp_path / "new/声.rttm"
    assert _diarize(source, target) == 0
    rows = json.loads(capsys.readouterr().out)["segments"]
    turns = parse_rttm(target)
    assert len(turns) == len(rows) > 0
    for turn, row in zip(turns, rows, strict=True):
        assert turn.start == pytest.approx(row["start"], abs=0.0005)
        assert turn.end == pytest.approx(row["end"], abs=0.001)
        assert turn.speaker == f"speaker_{row['speaker']:02d}"
    assert source.read_bytes() == original
