"""无需 Qt 或模型的 GUI 工程路径与子进程交接回归。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr import _paths
from bvr.cli import main
from bvr.errors import BvrError
from bvr.gui.commands import _project_has_speech
from bvr.gui.session import load_session
from bvr.gui.staging import ProjectStage


def _link(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("需要符号链接")


def _write(
    root: Path, *, speech: bool = True, track: str = "tracks/speech.1.wav"
) -> None:
    (root / "tracks").mkdir(parents=True)
    records = [{"track_id": "master", "kind": "master", "file": "master.wav"}]
    sf.write(root / "master.wav", np.full(2048, 0.25 if speech else -0.25), 16000)
    if speech:
        sf.write(root / "tracks/speech.1.wav", np.full(2048, 0.125), 16000)
        records.append(
            {
                "track_id": "speech.1",
                "kind": "speech",
                "display_name": "voice",
                "file": track,
            }
        )
    data = {
        "schema_version": "bvr.timeline.v1",
        "master_file": "master.wav",
        "tracks": records,
    }
    (root / "timeline.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("windows", [False, True])
def test_alias_dotdot_never_redirects_to_a_lexical_project(
    tmp_path, monkeypatch, windows
):
    local, real = tmp_path / "local", tmp_path / "real"
    _write(local / "job", speech=False)
    project = real / "job"
    _write(project, track="link/../speech.1.wav")
    (real / "child").mkdir()
    (project / "tracks" / "inner").mkdir()
    _link(local / "link", real / "child")
    _link(project / "link", project / "tracks" / "inner")
    sf.write(project / "speech.1.wav", np.full(2048, -0.125), 16000)
    if windows:
        # Win32 会在 stat/open/resolve 之前按字面折叠 ..。
        monkeypatch.setattr(_paths, "_WINDOWS", True)

        def folded(fn):
            return lambda path, *a, **kw: fn(Path(os.path.normpath(path)), *a, **kw)

        for method in ("stat", "open", "resolve"):
            monkeypatch.setattr(Path, method, folded(getattr(Path, method)))
    monkeypatch.chdir(local)
    argument = Path("link/../job")
    assert _project_has_speech(argument)
    for source in (argument, argument / "timeline.json"):
        s = load_session(source, 16000)
        assert s.project == project.resolve() and s.can_rerun
        assert [lane.samples[0, 0] for lane in s.lanes] == [0.25, 0.125]
    monkeypatch.chdir(tmp_path)
    s.check()
    (local / "link").unlink()
    _link(local / "link", local / "job")
    with pytest.raises(BvrError):
        s.check()


@pytest.mark.parametrize(
    "entry",
    [
        "missing/../master.wav",
        "master.wav/../master.wav",
        "master.wav/",
        "master.wav/.",
        "master.wav\0other",
    ],
)
def test_invalid_track_names_do_not_open_a_different_file(tmp_path, entry):
    _write(tmp_path, track=entry)
    with pytest.raises((ValueError, BvrError, OSError)):
        load_session(tmp_path, 16000)


def test_tracks_remain_in_project_and_foreign_sidecar_is_ignored(tmp_path):
    job = tmp_path / "job"
    _write(job, track="voice.wav")
    _link(job / "voice.wav", job / "tracks/speech.1.wav")
    data = {
        "schema_version": "bvr.timeline.v1",
        "tracks": [
            {
                "track_id": "speech.1",
                "utterances": [
                    {
                        "track_id": "speech.1",
                        "start_ms": 1,
                        "end_ms": 30,
                        "text": "other",
                    }
                ],
            }
        ],
    }
    outside = tmp_path / "other.json"
    outside.write_text(json.dumps(data), encoding="utf-8")
    _link(job / "timeline.asr.json", outside)
    s = load_session(job, 16000)
    assert not s.lanes[1].utterances
    (job / "voice.wav").unlink()
    other = tmp_path / "voice.wav"
    other.write_bytes((job / "tracks/speech.1.wav").read_bytes())
    _link(job / "voice.wav", other)
    with pytest.raises(BvrError):
        s.check()
    with pytest.raises(ValueError, match="之外"):
        load_session(job, 16000)


def test_gui_cli_preserves_the_raw_directory_constraint(tmp_path, monkeypatch):
    _write(tmp_path)
    run = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, "bvr.gui.window", SimpleNamespace(run=run))
    monkeypatch.chdir(tmp_path)
    assert main(["gui", "."]) == 0
    for name in ("timeline.json", "master.wav"):
        assert main(["gui", name]) == 0
        run.assert_called_with(tmp_path / name, None)
        for suffix in ("/", "/."):
            assert main(["gui", name + suffix]) == 1
    assert run.call_count == 3


def test_stage_uses_the_selected_directory_and_keeps_existing_names(
    tmp_path, monkeypatch
):
    local, real = tmp_path / "local", tmp_path / "real"
    local.mkdir()
    (real / "child").mkdir(parents=True)
    _link(local / "link", real / "child")
    (real / "input.bvr").mkdir()
    _link(real / "input.bvr-2", tmp_path / "missing")
    monkeypatch.chdir(local)
    stage = ProjectStage(Path("link/.."))
    try:
        assert stage.project.parent.parent == real.resolve()
        _write(stage.project)
        stage.accept_export()
        monkeypatch.chdir(tmp_path)
        assert stage.publish("input") == real.resolve() / "input.bvr-3"
    finally:
        stage.cleanup()
    assert (real / "input.bvr-2").is_symlink()
    assert not list(real.glob(".bvr-*"))
    assert list(local.iterdir()) == [local / "link"]


@pytest.mark.parametrize("when", ["before", "after"])
def test_switched_parent_alias_refuses_handoff(tmp_path, when):
    real, alias = tmp_path / "real", tmp_path / "alias"
    real.mkdir()
    _link(alias, real)
    stage = ProjectStage(alias)
    _write(stage.project)
    if when == "after":
        stage.accept_export()
    alias.unlink()
    _link(alias, tmp_path)
    with pytest.raises(BvrError):
        if when == "before":
            stage.accept_export()
        else:
            stage.publish("input")
    stage.cleanup()
    assert not list(real.iterdir()) and not (tmp_path / "input.bvr").exists()


@pytest.mark.parametrize(
    "replace", ["wrapper", "project", "manifest", "track", "rewrite", "unknown"]
)
def test_cleanup_only_unlinks_registered_files(tmp_path, replace):
    stage = ProjectStage(tmp_path)
    project = stage.project
    _write(project)
    stage.accept_export()
    if replace in ("wrapper", "project"):
        directory = project.parent if replace == "wrapper" else project
        directory.rename(tmp_path / "moved")
        directory.mkdir()
        foreign = directory / "private.txt"
    elif replace == "unknown":
        foreign = project / "private.txt"
    else:
        foreign = project / (
            "timeline.json" if replace == "manifest" else "tracks/speech.1.wav"
        )
        if replace != "rewrite":
            foreign.rename(tmp_path / "moved")
    foreign.write_bytes(b"private")
    with pytest.raises(BvrError):
        stage.publish("output")
    stage.cleanup()
    assert foreign.read_bytes() == b"private"
    assert not (tmp_path / "output.bvr").exists()


def test_unclaimed_files_never_become_owned_by_failed_child(tmp_path):
    stage = ProjectStage(tmp_path)
    sidecar = stage.project / "timeline.asr.json"
    _write(stage.project)
    stage.accept_export()
    sidecar.write_text('{"private":true}', encoding="utf-8")
    with pytest.raises(BvrError):
        stage.accept_transcript()
    stage.cleanup()
    assert sidecar.read_text(encoding="utf-8") == '{"private":true}'


def test_accepted_sidecar_rewrite_is_not_published_or_deleted(tmp_path):
    from bvr.asr.project import write_project_transcript

    stage = ProjectStage(tmp_path)
    _write(stage.project)
    stage.accept_export()
    write_project_transcript(
        SimpleNamespace(language="auto", use_itn=True, transcribe=lambda *a, **kw: []),
        stage.project,
    )
    stage.accept_transcript()
    sidecar = stage.project / "timeline.asr.json"
    sidecar.write_bytes(b"private")
    with pytest.raises(BvrError):
        stage.publish("out")
    stage.cleanup()
    assert not (tmp_path / "out.bvr").exists()
    assert sidecar.read_bytes() == b"private"


@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("foreign", ["empty", "name", "tracks", "audio"])
def test_new_sidecar_must_belong_to_the_new_export(tmp_path, required, foreign):
    from bvr.asr.project import write_project_transcript

    stage = ProjectStage(tmp_path)
    _write(stage.project)
    stage.accept_export()
    data = write_project_transcript(
        SimpleNamespace(language="auto", use_itn=True, transcribe=lambda *a, **kw: []),
        stage.project,
        write=False,
    )
    if foreign == "empty":
        data = {}
    elif foreign == "name":
        data["source_name"] = "another.wav"
    elif foreign == "tracks":
        data["tracks"] = []
    else:
        data["tracks"][1]["file"] = "alien.wav"
    sidecar = stage.project / "timeline.asr.json"
    blob = json.dumps(data).encode()
    sidecar.write_bytes(blob)
    with pytest.raises(BvrError):
        stage.accept_transcript(required=required)
    stage.cleanup()
    assert sidecar.read_bytes() == blob
