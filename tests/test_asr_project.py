"""只读转写、工程输入预检与已有字幕保护。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr import BvrError
from bvr.asr import Transcriber, project_io
from bvr.timeline import TimedToken, Utterance


@pytest.fixture
def engine():
    instance = object.__new__(Transcriber)
    instance.language = "zh"
    instance.use_itn = True
    instance._tracker = None

    def recognize(path, *, track_id, speaker_id, clips, progress):
        if clips == []:
            return ()
        if progress is not None:
            progress(0.5, "decoding")
        return (
            Utterance(
                track_id, speaker_id, 0, 1000, "你好", "zh", (TimedToken("好", 1000),)
            ),
        )

    instance.transcribe = Mock(side_effect=recognize)
    return instance


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "工程"
    root.mkdir()
    sf.write(root / "音频.wav", np.full(44100, 0.25, np.float32), 44100)
    data = {
        "schema_version": "bvr.timeline.v1",
        "tracks": [
            {"track_id": "a", "kind": "speech", "file": "音频.wav"},
            {"track_id": "b", "kind": "speech", "file": "音频.wav", "clips": []},
            {"kind": "other", "file": "missing.wav"},
        ],
        "future": {"value": 1},
    }
    (root / "timeline.json").write_text(json.dumps(data), encoding="utf-8-sig")
    return root


def update(project, change):
    manifest = project / "timeline.json"
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    change(data)
    manifest.write_text(json.dumps(data), encoding="utf-8")


def test_read_only_never_touches_sidecar_or_writes(engine, project, monkeypatch):
    manifest = project / "timeline.json"
    sidecar = project / "timeline.asr.json"
    sidecar.write_bytes(b"user data")
    before = manifest.read_bytes()
    original_open, original_stat = Path.open, Path.stat

    def guarded_open(path, mode="r", *args, **kwargs):
        assert path != sidecar and not set(mode).intersection("wax+")
        return original_open(path, mode, *args, **kwargs)

    def guarded_stat(path, *args, **kwargs):
        assert path != sidecar
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guarded_open)
        patch.setattr(Path, "stat", guarded_stat)
        patch.setattr(
            project_io, "NamedTemporaryFile", lambda **kw: pytest.fail("temporary file")
        )
        tracker = engine._tracker = Mock()
        result = engine.transcribe_project(project, write=False)
        assert "写入" not in tracker.finish.call_args.kwargs["detail"]
    assert manifest.read_bytes() == before and sidecar.read_bytes() == b"user data"
    first, second, other = result["tracks"]
    assert first["utterances"][0]["text"] == "你好"
    assert second["utterances"] == [] and "utterances" not in other
    assert result["future"] == {"value": 1}
    assert [call.kwargs["clips"] for call in engine.transcribe.call_args_list] == [
        None,
        [],
    ]
    sidecar.unlink()
    assert engine.transcribe_project(manifest) == result
    assert json.loads(sidecar.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("requested", [None, 2, 3])
def test_transcription_preserves_speaker_request_and_warnings(
    engine, project, requested
):
    # 旧工程也可能采用固定人数。第二条 speech 的选区和字幕都为空。
    metadata = {"speaker_count_estimated": False, "speakers_extracted": 2}
    warnings = ["existing"]
    if requested is not None:
        metadata["requested_num_speakers"] = requested
    if requested == 3:
        warnings.append("speech_track_count_differs_from_request")
    update(project, lambda data: data.update(metadata=metadata, warnings=warnings))
    result = engine.transcribe_project(project, write=False)
    assert not (project / "timeline.asr.json").exists()
    assert result == engine.transcribe_project(project)
    assert result == json.loads((project / "timeline.asr.json").read_text("utf-8"))
    assert result["warnings"] == warnings
    assert result["tracks"][1]["utterances"] == []
    assert {k: v for k, v in result["metadata"].items() if k != "asr"} == metadata


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_write_must_be_boolean(engine, project, value):
    with pytest.raises(TypeError, match="write"):
        engine.transcribe_project(project, write=value)
    engine.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(metadata=None),
        lambda d: d.update(duration_ms=True),
        lambda d: d["tracks"][2].update(track_id="a"),
        lambda d: d["tracks"][1].update(track_id=" "),
        lambda d: d["tracks"][1].update(speaker_id=123),
        lambda d: d["tracks"][1].update(duration_ms=-1),
        lambda d: d["tracks"][1].update(duration_ms=5000),
        lambda d: d["tracks"][1].update(duration_ms=200),
        lambda d: d["tracks"][1].update(file="../outside.wav"),
        lambda d: d["tracks"][1].update(clips=[{"start_ms": 0, "end_ms": 1001}]),
        lambda d: d["tracks"][1].update(clips=[{"start_ms": False, "end_ms": 10}]),
        lambda d: d["tracks"][1].update(clips=[{"start_ms": 90, "end_ms": 90}]),
    ],
)
def test_invalid_late_input_prevents_all_decoding(engine, project, change):
    update(project, change)
    for write in (False, True):
        with pytest.raises(BvrError):
            engine.transcribe_project(project, write=write)
    engine.transcribe.assert_not_called()
    assert not (project / "timeline.asr.json").exists()


def test_duration_rounding_clamps_token_and_caption(engine, project):
    update(project, lambda d: d.update(duration_ms=999))
    data = engine.transcribe_project(project, write=False)
    (row,) = data["tracks"][0]["utterances"]
    assert row["end_ms"] == row["tokens"][0]["time_ms"] == 999


@pytest.mark.parametrize("name", ["voice.wave", "voice", "voice.audio"])
def test_checks_wav_duration_without_standard_suffix(engine, project, name):
    (project / name).write_bytes((project / "音频.wav").read_bytes())
    update(
        project,
        lambda d: d["tracks"][1].update(
            file=name, clips=[{"start_ms": 2000, "end_ms": 2700}]
        ),
    )
    with pytest.raises(BvrError, match="片段区间"):
        engine.transcribe_project(project, write=False)
    engine.transcribe.assert_not_called()


def test_duplicate_keys_are_invalid(engine, project):
    (project / "timeline.json").write_text(
        '{"schema_version":"bvr.timeline.v1","tracks":[],"tracks":[]}', encoding="utf-8"
    )
    with pytest.raises(BvrError, match="重复"):
        engine.transcribe_project(project)
    engine.transcribe.assert_not_called()


def test_rewrite_owned_subtitles_but_not_handwritten_source(engine, project):
    target = project / "timeline.asr.json"
    target.write_text("{}", encoding="utf-8")
    engine.transcribe_project(project)
    engine.language = "en"
    assert engine.transcribe_project(target)["metadata"]["asr"]["language"] == "en"
    assert (
        json.loads(target.read_text(encoding="utf-8"))["metadata"]["asr"]["language"]
        == "en"
    )
    source = (project / "timeline.json").read_bytes()
    target.write_bytes(source)
    with pytest.raises(BvrError):
        engine.transcribe_project(target)
    assert target.read_bytes() == source
    assert engine.transcribe_project(target, write=False)["future"]["value"] == 1


@pytest.mark.parametrize(
    "kind",
    [
        "text",
        "malformed",
        "other_json",
        "manifest",
        "hardlink",
        "symlink",
        "dangling",
        "directory",
    ],
)
def test_writing_protects_non_asr_files_and_aliases(engine, project, kind):
    target = project / "timeline.asr.json"
    manifest = project / "timeline.json"
    source = manifest.read_bytes()
    if kind == "directory":
        target.mkdir()
    elif kind in ("symlink", "dangling"):
        try:
            target.symlink_to(manifest if kind == "symlink" else project / "absent")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
    elif kind == "hardlink":
        target.hardlink_to(manifest)
    else:
        target.write_bytes(
            {
                "text": b"keep",
                "malformed": b'{"x":',
                "other_json": b'{"text":"keep"}',
                "manifest": source,
            }[kind]
        )
    before = target.lstat()
    with pytest.raises(BvrError):
        engine.transcribe_project(project)
    assert target.lstat().st_ino == before.st_ino
    assert manifest.read_bytes() == source
    engine.transcribe.assert_not_called()
    assert engine.transcribe_project(project, write=False)["future"] == {"value": 1}


@pytest.mark.parametrize("name", ["timeline.json", "音频.wav"])
def test_rejects_links_leaving_project_before_decode(engine, project, name):
    path = project / name
    external = project.parent / name
    path.rename(external)
    try:
        path.symlink_to(external)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(BvrError):
        engine.transcribe_project(project, write=False)
    engine.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(master_file="timeline.asr.json"),
        lambda d: d["tracks"][2].update(file="nested/../timeline.asr.json"),
        lambda d: d["tracks"][1].update(file="./timeline.asr.json"),
    ],
)
def test_sidecar_cannot_be_an_audio_output_even_if_missing(engine, project, change):
    update(project, change)
    with pytest.raises(BvrError, match="冲突"):
        engine.transcribe_project(project)
    assert not (project / "timeline.asr.json").exists()


@pytest.mark.parametrize(
    "change", ["new", "existing", "manifest", "serialization", "rename"]
)
def test_failures_preserve_user_edits_and_last_good_sidecar(
    engine, project, monkeypatch, change
):
    target = project / "timeline.asr.json"
    manifest = project / "timeline.json"
    if change != "new":
        engine.transcribe_project(project)
    saved = target.read_bytes() if target.exists() else None
    dump = json.dump

    def concurrent(*a, **kw):
        dump(*a, **kw)
        if change == "serialization":
            raise OSError("disk full")
        if change == "manifest":
            manifest.write_bytes(b"new source")
        elif change in ("new", "existing"):
            target.write_bytes(b"keep")

    monkeypatch.setattr(json, "dump", concurrent)
    if change == "rename":
        monkeypatch.setattr(
            project_io.os, "replace", Mock(side_effect=OSError("cannot publish"))
        )
    with pytest.raises((BvrError, OSError)):
        engine.transcribe_project(project)
    assert target.read_bytes() == (b"keep" if change in ("new", "existing") else saved)
    assert not list(project.glob("*.tmp"))


def test_no_speech_or_missing_clips_remain_valid(engine, project):
    update(project, lambda d: d.update(tracks=[]))
    timeline = engine.transcribe_project(project, write=False)
    assert timeline["tracks"] == []
    engine.transcribe.assert_not_called()
    assert not (project / "timeline.asr.json").exists()


def test_audio_changed_by_progress_callback_does_not_emit_stale_captions(
    engine, project
):
    engine._tracker = Mock()
    engine._tracker.start.side_effect = lambda *a, **kw: (
        project / "音频.wav"
    ).write_bytes(b"new source")
    with pytest.raises(BvrError, match="语音文件已更改"):
        engine.transcribe_project(project)
    engine.transcribe.assert_not_called()
    assert not (project / "timeline.asr.json").exists()


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("stage", ["start", "update"])
@pytest.mark.parametrize(
    "change", ["internal", "external", "sidecar", "delete", "parent"]
)
def test_rechecks_each_audio_alias(engine, project, write, stage, change):
    source = project / "音频.wav"
    target = project / "timeline.asr.json"
    target.write_bytes(b"{}")
    other = project / "other"
    other.mkdir()
    (other / source.name).write_bytes(source.read_bytes())
    external = project.parent / source.name
    external.write_bytes(source.read_bytes())
    directory = change == "parent"
    alias = project / "alias"
    try:
        alias.symlink_to(
            project if directory else source, target_is_directory=directory
        )
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    # 第二条轨仍直接使用原文件。只检查唯一的解码路径会漏掉第一条轨的变更。
    file = alias / source.name if directory else alias
    update(
        project, lambda d: d["tracks"][0].update(file=str(file.relative_to(project)))
    )

    def redirect(*args, **kwargs):
        alias.unlink()
        if change != "delete":
            destination = {
                "internal": other / source.name,
                "external": external,
                "sidecar": target,
                "parent": other,
            }[change]
            alias.symlink_to(destination, target_is_directory=directory)

    engine._tracker = Mock()
    getattr(engine._tracker, stage).side_effect = redirect
    with pytest.raises(BvrError):
        engine.transcribe_project(project, write=write)
    if stage == "start":
        engine.transcribe.assert_not_called()
    assert target.read_bytes() == b"{}"
    assert not list(project.glob("*.tmp"))


@pytest.mark.parametrize("source", ["master", "other", "speech"])
def test_alias_cannot_switch_to_output_during_serialization(
    engine, project, source, monkeypatch
):
    target = project / "timeline.asr.json"
    target.write_bytes(b"{}")
    alias = project / "linked.wav"
    try:
        alias.symlink_to(project / "音频.wav")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    if source == "master":
        update(project, lambda d: d.update(master_file=alias.name))
    else:
        index = 0 if source == "speech" else 2
        update(project, lambda d: d["tracks"][index].update(file=alias.name))
    dump = json.dump

    def switch(*args, **kwargs):
        dump(*args, **kwargs)
        alias.unlink()
        alias.symlink_to(target)

    monkeypatch.setattr(json, "dump", switch)
    with pytest.raises(BvrError, match="冲突"):
        engine.transcribe_project(project)
    assert target.read_bytes() == b"{}"
    assert not list(project.glob("*.tmp"))


def test_competing_creator_keeps_new_file(engine, project, monkeypatch):
    link = project_io.os.link

    def rival(temp, output):
        output.write_bytes(b"private subtitles")
        link(temp, output)

    monkeypatch.setattr(project_io.os, "link", rival)
    with pytest.raises(OSError):
        engine.transcribe_project(project)
    assert (project / "timeline.asr.json").read_bytes() == b"private subtitles"
    assert not list(project.glob("*.tmp"))


def test_filesystem_without_hardlinks(engine, project, monkeypatch):
    import errno

    monkeypatch.setattr(
        project_io.os, "link", Mock(side_effect=OSError(errno.ENOTSUP, "no hard links"))
    )
    result = engine.transcribe_project(project)
    assert (
        json.loads((project / "timeline.asr.json").read_text(encoding="utf-8"))
        == result
    )


def _link(path, target, *, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


@pytest.mark.parametrize("entry", ["manifest", "speech"])
@pytest.mark.parametrize("kind", ["missing", "file", "indirect", "slash", "dot", "nul"])
def test_invalid_components_cannot_select_nearby_inputs(engine, project, entry, kind):
    name = "timeline.json" if entry == "manifest" else "音频.wav"
    (project / "regular").write_text("ordinary", encoding="utf-8")
    bad = {
        "missing": f"missing/../{name}",
        "file": f"regular/../{name}",
        "indirect": "dangling",
        "slash": name + "/",
        "dot": name + "/.",
        "nul": name + "\0",
    }[kind]
    if kind == "indirect":
        _link(project / bad, f"regular/../{name}")
    incoming = f"{project}/{bad}"
    if entry == "speech":
        update(project, lambda d: d["tracks"][1].update(file=bad))
        incoming = str(project)
    sidecar = project / "timeline.asr.json"
    sidecar.write_bytes(b"{}")
    for write in (False, True):
        with pytest.raises(BvrError):
            engine.transcribe_project(incoming, write=write)
    engine.transcribe.assert_not_called()
    assert sidecar.read_bytes() == b"{}"


def test_empty_project_name_never_selects_cwd(engine, project, monkeypatch):
    monkeypatch.chdir(project)
    with pytest.raises(BvrError):
        engine.transcribe_project("")
    engine.transcribe.assert_not_called()
    assert engine.transcribe_project(".", write=False)["future"] == {"value": 1}


def test_invalid_parent_before_symlink_loop_is_still_a_project_error(engine, project):
    _link(project / "loop", "loop")
    _link(project / "bad", "missing/../loop")
    update(project, lambda d: d["tracks"][0].update(file="bad"))
    previous = project / "timeline.asr.json"
    previous.write_bytes(b"{}")
    for write in (False, True):
        with pytest.raises(BvrError):
            engine.transcribe_project(project, write=write)
    engine.transcribe.assert_not_called()
    assert previous.read_bytes() == b"{}"


def test_project_and_audio_aliases_keep_real_parent_across_chdir(
    engine, project, monkeypatch
):
    child = project / "nested"
    child.mkdir()
    _link(project.parent / "alias", child, directory=True)
    sub = project / "实际"
    leaf = sub / "子"
    leaf.mkdir(parents=True)
    other = sub / "音频.wav"
    other.write_bytes((project / other.name).read_bytes())
    _link(project / "音轨", leaf, directory=True)
    update(project, lambda d: d["tracks"][0].update(file="音轨/../音频.wav"))
    monkeypatch.chdir(project.parent)
    engine._tracker = Mock()
    engine._tracker.start.side_effect = lambda *a, **kw: monkeypatch.chdir(child)
    result = engine.transcribe_project("alias/../timeline.json")
    assert engine.transcribe.call_args_list[0].args[0].samefile(other)
    assert result == json.loads((project / "timeline.asr.json").read_text("utf-8"))
    assert not (project.parent / "timeline.asr.json").exists()


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("manifest", [False, True])
@pytest.mark.parametrize("stage", ["start", "update"])
def test_changed_project_alias_aborts_before_accessing_another_root(
    engine, project, write, manifest, stage
):
    alias = project.parent / "active"
    _link(alias, project, directory=True)
    other = project.parent / "other"
    other.mkdir()
    previous = project / "timeline.asr.json"
    previous.write_bytes(b"{}")

    def redirect(*args, **kwargs):
        alias.unlink()
        _link(alias, other, directory=True)

    engine._tracker = Mock()
    getattr(engine._tracker, stage).side_effect = redirect
    with pytest.raises(BvrError, match="工程目录已更改"):
        engine.transcribe_project(
            alias / "timeline.json" if manifest else alias, write=write
        )
    assert engine.transcribe.call_count == (0 if stage == "start" else 1)
    assert previous.read_bytes() == b"{}" and not list(other.iterdir())
    assert not list(project.glob("*.tmp"))


def test_replaced_directory_rejected_even_with_same_input_files(engine, project):
    # 硬链接在绑定前建立，文件版本不会因目录更换而改变。
    replacement = project.parent / "swap"
    replacement.mkdir()
    for name in ("音频.wav", "timeline.json"):
        (replacement / name).hardlink_to(project / name)

    def switch(*args, **kwargs):
        project.rename(project.parent / "old")
        replacement.rename(project)

    engine._tracker = Mock()
    engine._tracker.start.side_effect = switch
    with pytest.raises(BvrError, match="工程目录已更改"):
        engine.transcribe_project(project)
    engine.transcribe.assert_not_called()
    assert not (project / "timeline.asr.json").exists()


def test_project_alias_changed_while_serializing_keeps_old_subtitles(
    engine, project, monkeypatch
):
    alias = project.parent / "active"
    _link(alias, project, directory=True)
    previous = project / "timeline.asr.json"
    previous.write_bytes(b"{}")
    dump = json.dump

    def redirect(*args, **kwargs):
        dump(*args, **kwargs)
        alias.unlink()
        _link(alias, project.parent, directory=True)

    monkeypatch.setattr(json, "dump", redirect)
    with pytest.raises(BvrError, match="工程目录已更改"):
        engine.transcribe_project(alias)
    assert previous.read_bytes() == b"{}" and not list(project.glob("*.tmp"))
    assert not (project.parent / previous.name).exists()
