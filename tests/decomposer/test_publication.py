"""通过公开分轨接口检查已有工程、用户录音和发布失败的边界。"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr import AudioLoadError, BvrError, Decomposer, DecompositionConfig, ModelError
from bvr.decomposer import service
from bvr.decomposer.publication import track_file

from .helpers import _tone

AUDIO = (_tone(210, 0.1, 1), 16000)
SILENCE = (np.zeros(8000, np.float32), 16000)


@pytest.fixture
def engine(monkeypatch):
    """只替换模型，保留真实解码、母带和残差渲染、清单与进度。"""
    monkeypatch.setattr(
        service, "ensure_models", lambda *a, **kw: SimpleNamespace(silero_vad="unused")
    )
    monkeypatch.setattr(
        service,
        "load_speaker_embedder",
        lambda *a: (SimpleNamespace(model_id="dummy"), "hash"),
    )
    monkeypatch.setattr(service, "SileroSegmenter", lambda *a: object())
    instance = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_speakers=1,
            single="speech",
            overwrite=True,
            enable_target_extraction=False,
            enable_diarization=False,
            enable_blind_speaker_separation=False,
            enable_background_reduction=False,
        )
    )
    instance._extract_conventional_speech_tracks = lambda x: ([], x.copy(), [])
    return instance


@pytest.fixture
def project(engine, tmp_path):
    output = tmp_path / "project"
    old = engine.decompose(AUDIO, output, source_name="first")
    assert [t.track_id for t in old.tracks] == ["master", "background"]
    (output / "timeline.asr.json").write_text(json.dumps(old.to_dict()))
    private = output / "tracks/private"
    private.mkdir()
    (private / "original.flac").write_bytes(b"personal recording")
    (output / "tracks/speech.custom.wav").write_bytes(b"not owned")
    (output / "notes").write_text("user notes")
    return output


def snapshot(folder):
    return {
        p.relative_to(folder): p.read_bytes() if p.is_file() else None
        for p in folder.rglob("*")
    }


def test_overwrite_removes_retired_tracks_and_invalidates_asr(engine, project):
    raw = project / "tracks/private/source.wav"
    sf.write(raw, *SILENCE)
    before = snapshot(project)
    new = engine.decompose(raw, project)
    assert new.source_name == "source.wav"
    assert not (project / "tracks/background.wav").exists()
    assert not (project / "timeline.asr.json").exists()
    assert sf.info(project / "master.wav").frames == 8000
    assert json.loads((project / "timeline.json").read_text()) == new.to_dict()
    for name in (
        raw,
        project / "tracks/private/original.flac",
        project / "tracks/speech.custom.wav",
        project / "notes",
    ):
        assert name.read_bytes() == before[name.relative_to(project)]
    assert not list(project.glob(".bvr-*"))


def test_empty_directory_and_no_overwrite(engine, tmp_path):
    engine.config = replace(engine.config, overwrite=False)
    engine.decompose(AUDIO, tmp_path)
    before = snapshot(tmp_path)
    with pytest.raises(BvrError, match="输出目录非空"):
        engine.decompose(SILENCE, tmp_path)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "stage", ["decode", "model", "master", "track", "manifest", "progress"]
)
def test_before_publish_failure_retains_project(engine, project, stage, monkeypatch):
    before = snapshot(project)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    source = AUDIO
    error = OSError
    if stage == "decode":
        source, error = b"not audio", AudioLoadError
    elif stage == "model":

        def broken_model(*a):
            raise ModelError("failed")

        monkeypatch.setattr(engine, "_extract_speech_tracks", broken_model)
        error = ModelError
    elif stage == "manifest":
        monkeypatch.setattr(Path, "write_text", fail)
    elif stage in ("master", "track"):
        write = sf.write

        def broken_write(path, *args, **kwargs):
            if stage == "master" or path.name == "background.wav":
                fail()
            write(path, *args, **kwargs)

        monkeypatch.setattr(sf, "write", broken_write)
    else:
        error = RuntimeError

    def progress(event):
        if stage == "progress" and event.stage == "write":
            raise RuntimeError("cancel")

    with pytest.raises(error):
        engine.decompose(source, project, progress=progress)
    assert snapshot(project) == before


@pytest.mark.parametrize("fail_at", range(1, 8))
@pytest.mark.parametrize(
    "after,error", [(False, OSError), (True, OSError), (True, KeyboardInterrupt)]
)
def test_each_backup_or_publish_failure_rolls_back(
    engine, project, monkeypatch, fail_at, after, error
):
    before = snapshot(project)
    original = Path.replace
    steps = []

    def fault(path, destination):
        steps.append(path)
        if len(steps) == fail_at:
            if after:
                original(path, destination)
            raise error("interrupted")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", fault)
    with pytest.raises(error, match="interrupted"):
        engine.decompose(AUDIO, project, source_name="next")
    assert snapshot(project) == before


@pytest.mark.parametrize("recovery_error", [PermissionError, KeyboardInterrupt])
def test_failed_recovery_keeps_original_files_and_reports_location(
    engine, project, monkeypatch, recovery_error
):
    before = snapshot(project)
    original = Path.replace

    def fault(path, destination):
        if ".bvr-backup-" in str(path):
            raise recovery_error("rollback failed")
        if ".bvr-stage-" in str(path):
            raise PermissionError("volume became read-only")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", fault)
    with pytest.raises(BvrError, match="未还原") as error:
        engine.decompose(SILENCE, project)
    (backup,) = project.glob(".bvr-backup-*")
    assert str(backup) in str(error.value)
    for name in (
        "timeline.json",
        "timeline.asr.json",
        "master.wav",
        "tracks/background.wav",
    ):
        assert (backup / name).read_bytes() == before[Path(name)]
    assert not list(project.glob(".bvr-stage-*"))


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_new_directory_rename_took_effect_before_exception(
    engine, tmp_path, monkeypatch, error
):
    target = tmp_path / "created"
    rename = Path.rename

    def fault(path, destination):
        result = rename(path, destination)
        if destination == target:
            raise error("interrupted")
        return result

    monkeypatch.setattr(Path, "rename", fault)
    with pytest.raises(error):
        engine.decompose(AUDIO, target)
    assert not list(tmp_path.iterdir())


def test_output_alias_with_parent_component_and_empty_directory(engine, tmp_path):
    engine.config = replace(engine.config, overwrite=False)
    (tmp_path / "mid").mkdir()
    (tmp_path / "blank").mkdir()
    engine.decompose(AUDIO, tmp_path / "mid/../blank")
    assert (tmp_path / "blank/master.wav").is_file()


@pytest.mark.parametrize("before", [True, False])
def test_input_symlink_checked_before_and_after_render(
    engine, tmp_path, project, before
):
    alias = tmp_path / "input.wav"
    other = tmp_path / "other.wav"
    sf.write(other, *AUDIO)
    track = project / "tracks/background.wav"
    try:
        alias.symlink_to(track if before else other)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    def redirect(event):
        if event.stage == "write":
            alias.unlink()
            alias.symlink_to(other if before else track)

    previous = snapshot(project)
    with pytest.raises(BvrError, match="输入音频"):
        engine.decompose(str(alias), project, progress=redirect)
    assert snapshot(project) == previous
    with pytest.raises(AudioLoadError):
        engine.decompose(tmp_path / "missing.wav", project)


@pytest.mark.parametrize(
    "name",
    ["master.wav", "tracks/background.wav", "timeline.json", "timeline.asr.json"],
)
def test_unowned_file_collisions_never_replace_user_data(engine, tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"user file")
    before = snapshot(tmp_path)
    with pytest.raises(BvrError):
        engine.decompose(AUDIO, tmp_path)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("name", ["master.wav", "tracks/background.wav"])
def test_prevent_replacing_input_including_aliases(engine, project, tmp_path, name):
    original = project / name
    alias = tmp_path / "input.wav"
    alias.hardlink_to(original)
    before = snapshot(project)
    for path in (original, alias):
        with pytest.raises(BvrError, match="输入音频"):
            engine.decompose(path, project)
        assert snapshot(project) == before


@pytest.mark.parametrize(
    "name",
    [
        ".",
        "tracks",
        "master.wav",
        "tracks/background.wav",
        "timeline.json",
        "timeline.asr.json",
    ],
)
@pytest.mark.parametrize("dangling", [False, True])
def test_refuse_linked_output_components(engine, tmp_path, name, dangling):
    output = tmp_path / "project"
    link = output / name
    link.parent.mkdir(parents=True, exist_ok=True)
    external = tmp_path / "external"
    directory = name in (".", "tracks")
    if not dangling:
        if directory:
            external.mkdir()
            (external / "personal").write_bytes(b"keep")
        else:
            external.write_bytes(b"keep")
    try:
        link.symlink_to(external, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    before = snapshot(tmp_path)
    with pytest.raises(BvrError):
        engine.decompose(AUDIO, output)
    assert link.is_symlink() and snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "case",
    [
        "bad_key",
        "wrong_kind",
        "wrong_path",
        "duplicate",
        "no_master",
        "not_v1",
        "duplicate_json",
    ],
)
def test_invalid_old_manifest_does_not_grant_delete_permissions(engine, project, case):
    manifest = project / "timeline.json"
    doc = json.loads(manifest.read_text())
    track = doc["tracks"][1]
    if case == "bad_key":
        track.update(
            track_id="speech.a/../../notes",
            kind="speech",
            file="tracks/speech.a/../../notes.wav",
        )
    elif case == "wrong_kind":
        track["kind"] = "speech"
    elif case == "wrong_path":
        track["file"] = "tracks/speech.custom.wav"
    elif case == "duplicate":
        doc["tracks"].append(track)
    elif case == "no_master":
        doc["tracks"] = [track]
    elif case == "not_v1":
        doc["schema_version"] = "v2"
    raw = json.dumps(doc)
    if case == "duplicate_json":
        raw = '{"master_file":"personal.wav",' + raw[1:]
    manifest.write_text(raw)
    before = snapshot(project)
    with pytest.raises(BvrError):
        engine.decompose(AUDIO, project)
    assert snapshot(project) == before


def test_only_reserved_empty_asr_placeholder_is_retired(engine, tmp_path):
    placeholder = tmp_path / "timeline.asr.json"
    placeholder.write_text("{}")
    with pytest.raises(AudioLoadError):
        engine.decompose(b"bad", tmp_path)
    assert placeholder.read_text() == "{}"
    engine.decompose(AUDIO, tmp_path)
    assert not placeholder.exists()


def test_publish_only_then_report_completion_and_reset_progress(
    engine, project, caplog
):
    done = []
    events = []

    def callback(event):
        events.append(event)
        if event.fraction == 1.0:
            done.append(
                json.loads((project / "timeline.json").read_text())["source_name"]
            )
            raise RuntimeError("callback stopped")

    for index, name in enumerate(("second", "third"), 1):
        events.clear()
        result = engine.decompose(AUDIO, project, source_name=name, progress=callback)
        assert result.source_name == name
        assert events[0].fraction == 0 and events[-1].fraction == 1
        assert len(done) == index
    assert done == ["second", "third"]
    assert "进度回调失败" in caplog.text
    engine.decompose(AUDIO, project)
    assert len(done) == 2


@pytest.mark.parametrize(
    "name", ["master.wav", "timeline.asr.json", "tracks/background.wav"]
)
def test_file_changed_while_rendering_is_preserved(engine, project, name):
    path = project / name
    if name == "timeline.asr.json":
        path.unlink()

    def mutate(event):
        if event.stage == "write":
            path.write_bytes(b"external edit")

    with pytest.raises(BvrError, match="已被修改"):
        engine.decompose(AUDIO, project, progress=mutate)
    assert path.read_bytes() == b"external edit"
    assert not list(project.glob(".bvr-*"))


def test_new_output_not_visible_during_render_and_no_clobber(engine, tmp_path):
    out = tmp_path / "new"

    def occupy(event):
        if event.stage == "write" and not out.exists():
            out.mkdir()

    with pytest.raises(BvrError, match="已被创建"):
        engine.decompose(AUDIO, out, progress=occupy)
    assert out.is_dir() and not list(out.iterdir())
    assert not list(tmp_path.glob(".bvr-*"))


@pytest.mark.parametrize(
    "key", ["speech.x/y", "speech.x\\y", "speech.x:alternate", "speech..", "other"]
)
def test_invalid_track_ids_are_rejected_before_any_file_is_opened(key):
    with pytest.raises(BvrError):
        track_file(key, "speech")


def test_rollback_removes_new_only_tracks_and_restores_silent_project(
    engine, tmp_path, monkeypatch
):
    engine.decompose(SILENCE, tmp_path)
    before = snapshot(tmp_path)
    original = Path.replace

    def fault(path, destination):
        if ".bvr-stage-" in str(path) and path.name == "timeline.json":
            assert (tmp_path / "tracks/background.wav").exists()
            raise OSError("cannot publish manifest")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", fault)
    with pytest.raises(OSError, match="publish manifest"):
        engine.decompose(AUDIO, tmp_path)
    assert snapshot(tmp_path) == before


def test_decode_pins_input_before_callbacks_but_keeps_alias_name(
    engine, project, tmp_path
):
    original = tmp_path / "外部音频.wav"
    sf.write(original, *SILENCE)
    alias = tmp_path / "别名.wav"
    try:
        alias.symlink_to(original)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    redirected = []

    def redirect(event):
        if event.detail == "正在读取并解码音频":
            alias.unlink()
            alias.symlink_to(project / "tracks/background.wav")
            redirected.append(True)
        elif event.stage == "speech" and alias.resolve() != original:
            alias.unlink()
            alias.symlink_to(original)

    result = engine.decompose(alias, project, progress=redirect)
    assert redirected and result.source_name == alias.name
    assert sf.info(project / "master.wav").frames == 8000
    assert sf.info(original).frames == 8000


@pytest.mark.parametrize(
    "bad", ["missing/..", "ordinary/..", "broken", "loop", "hidden", "denied/.."]
)
def test_untraversable_paths_cannot_replace_a_nearby_project(
    engine, project, tmp_path, bad
):
    source = tmp_path / "source.wav"
    sf.write(source, *SILENCE)
    (tmp_path / "ordinary").write_text("file")
    prefix = tmp_path / bad
    denied = tmp_path / "denied"
    if bad == "denied/..":
        denied.mkdir()
        denied.chmod(0)
    elif bad in {"broken", "hidden", "loop"}:
        try:
            prefix.symlink_to(
                {"broken": "missing/..", "hidden": "ordinary/..", "loop": "loop"}[bad],
                target_is_directory=True,
            )
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
    previous = snapshot(project)
    try:
        if bad == "denied/..":
            try:
                prefix.stat()
            except PermissionError:
                pass
            else:
                pytest.skip("current user can traverse chmod 000")
        with pytest.raises(AudioLoadError):
            engine.decompose(prefix / source.name, project)
        with pytest.raises(BvrError):
            engine.decompose(SILENCE, prefix / project.name)
        with pytest.raises(BvrError):
            engine.decompose(SILENCE, prefix / "nested" / "new")
        assert snapshot(project) == previous
        assert not (tmp_path / "missing").exists()
        assert not (tmp_path / "nested").exists()
    finally:
        if denied.exists():
            denied.chmod(0o700)


@pytest.mark.parametrize("suffix", ["/", "/.", "/..", "\0part"])
def test_invalid_raw_audio_filename_rejected_before_output(
    engine, tmp_path, suffix
):
    source = tmp_path / "声音.wav"
    sf.write(source, *SILENCE)
    with pytest.raises(AudioLoadError):
        engine.decompose(str(source) + suffix, tmp_path / "new" / "job")
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("mode", ["new", "update", "terminal_parent"])
def test_real_parent_and_directory_alias_are_pinned_until_publish(
    engine, project, tmp_path, monkeypatch, mode
):
    child = tmp_path / "child"
    child.mkdir()
    other = tmp_path / "other"
    (other / "child").mkdir(parents=True)
    (other / project.name).mkdir()
    note = other / project.name / "private"
    note.write_bytes(b"keep")
    alias = tmp_path / "local" / "link"
    alias.parent.mkdir()
    try:
        alias.symlink_to(child, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    relative = Path("link/..") / ("new" if mode == "new" else project.name)
    if mode == "terminal_parent":
        relative = relative / "tracks" / ".."
    monkeypatch.chdir(alias.parent)
    before = snapshot(project)

    def redirect(event):
        if event.stage == "write" and alias.samefile(child):
            alias.unlink()
            alias.symlink_to(other / "child", target_is_directory=True)
            monkeypatch.chdir(other)

    with pytest.raises(BvrError, match="已更改"):
        engine.decompose(SILENCE, relative, progress=redirect)
    assert snapshot(project) == before
    assert not (tmp_path / "new").exists()
    assert not (other / "new").exists()
    assert note.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".bvr-*"))

    alias.unlink()
    alias.symlink_to(child, target_is_directory=True)
    monkeypatch.chdir(alias.parent)
    source = tmp_path / "录音.wav"
    sf.write(source, *SILENCE)
    recovered = engine.decompose(
        "link/../录音.wav", f"{relative}/", progress=lambda e: monkeypatch.chdir(other)
    )
    assert recovered.source_name == source.name
    output = alias.parent / relative
    if os.name == "nt":
        output = alias.resolve(strict=True).parent / ("new" if mode == "new" else project.name)
    assert sf.info(output / "master.wav").frames == 8000
    assert list(alias.parent.iterdir()) == [alias]


@pytest.mark.parametrize("component", ["output", "temporary", "stage", "tracks"])
def test_callback_replacing_staging_root_never_writes_or_deletes_its_replacement(
    engine, project, tmp_path, component, caplog
):
    moved = tmp_path / "displaced"
    protected = []

    def redirect(event):
        if event.stage != "write" or protected:
            return
        tmp = next(project.glob(".bvr-stage-*"))
        stage = tmp / "project"
        root = {
            "output": project,
            "temporary": tmp,
            "stage": stage,
            "tracks": stage / "tracks",
        }[component]
        root.rename(moved)
        replaced = stage if component != "tracks" else root
        replaced.mkdir(parents=True)
        note = replaced / "master.wav"
        note.write_bytes(b"private")
        protected.append(note)

    with pytest.raises(BvrError, match="已更改"):
        engine.decompose(SILENCE, project, progress=redirect)
    assert moved.is_dir() and protected[0].read_bytes() == b"private"
    assert list(protected[0].parent.iterdir()) == protected
    assert "跳过清理" in caplog.text


@pytest.mark.parametrize(
    "filename",
    ["master.wav", "tracks/background.wav", "timeline.json", "notes", "tracks/private"],
)
@pytest.mark.parametrize("abort", [False, True])
def test_cleanup_leaves_unregistered_stage_files_alone(
    engine, project, tmp_path, filename, abort, caplog
):
    original = snapshot(project)
    protected = []

    def occupy(event):
        if event.stage == "write" and not protected:
            path = next(project.glob(".bvr-stage-*/project")) / filename
            path.write_bytes(b"private")
            protected.append(path)
            if abort:
                raise RuntimeError("stop")

    with pytest.raises(RuntimeError if abort else BvrError):
        engine.decompose(AUDIO, project, progress=occupy)
    assert protected[0].read_bytes() == b"private"
    assert "跳过清理" in caplog.text
    for relative, data in original.items():
        if data is not None:
            assert (project / relative).read_bytes() == data
    assert not list(tmp_path.glob(".bvr-*"))


def test_replaced_master_in_staging_cannot_be_published_or_cleaned(
    engine, tmp_path, caplog
):
    out = tmp_path / "out"
    protected = []

    def substitute(event):
        if event.stage == "write" and not protected:
            path = next(tmp_path.glob(".bvr-stage-*/project")) / "master.wav"
            if path.exists():
                path.rename(tmp_path / "master-original")
                path.write_bytes(b"private")
                protected.append(path)

    with pytest.raises(BvrError, match="已更改"):
        engine.decompose(AUDIO, out, progress=substitute)
    assert protected[0].read_bytes() == b"private"
    assert not out.exists() and "跳过清理" in caplog.text


@pytest.mark.parametrize("phase", ["prepare", "speech", "write", "done"])
def test_decompose_rejects_nested_and_concurrent_jobs_without_touching_owner(
    engine, tmp_path, phase
):
    target = tmp_path / "active"
    unused = tmp_path / "sub" / "rejected"
    events = []
    exercised = []

    def report(event):
        events.append(event)
        current = "done" if event.fraction == 1 else event.stage
        if current != phase or exercised:
            return
        state = (
            engine._music_first_state,
            engine._pending_speech_bus,
            engine._gallery_snapshot,
        )
        music, bus, snapshot = object(), object(), object()
        engine._music_first_state = music
        engine._pending_speech_bus = bus
        engine._gallery_snapshot = snapshot
        tracker = engine._progress_tracker
        try:
            # 用缺失的输入验证抢占任务连路径检查都没有开始。
            with pytest.raises(BvrError, match="重入"):
                engine.decompose(tmp_path / "missing.wav", unused)
            # 持有任务同步等待另一线程返回，不能在锁内排队。
            for _ in range(2):
                request = pool.submit(engine.decompose, SILENCE, unused)
                with pytest.raises(BvrError, match="正在分轨"):
                    request.result(timeout=3)
            assert engine._progress_tracker is tracker
            assert engine._music_first_state is music
            assert engine._pending_speech_bus is bus
            assert engine._gallery_snapshot is snapshot
            exercised.append(True)
        finally:
            engine._music_first_state, engine._pending_speech_bus, engine._gallery_snapshot = state

    with ThreadPoolExecutor(1) as pool:
        result = engine.decompose(AUDIO, target, progress=report)
        assert exercised and events[0].fraction == 0 and events[-1].fraction == 1
        assert sum(e.fraction == 1 for e in events) == 1
        assert not unused.parent.exists()
        assert json.loads((target / "timeline.json").read_text()) == result.to_dict()
        # 同一个工作线程之前争抢失败，原持有者结束后也应能正常调用。
        pool.submit(engine.decompose, SILENCE, unused).result(timeout=3)
    assert sf.info(unused / "master.wav").frames == 8000


def test_separate_instances_can_submit_in_parallel(engine, tmp_path):
    other = Decomposer(engine.config)
    other._extract_conventional_speech_tracks = engine._extract_conventional_speech_tracks
    started = Barrier(2)

    def run(instance, source, name):
        events = []

        def report(event):
            if not events:
                started.wait(timeout=3)
            events.append(event)

        result = instance.decompose(source, tmp_path / name, source_name=name, progress=report)
        assert events[0].fraction == 0 and events[-1].fraction == 1
        return result.source_name

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, engine, AUDIO, "first")
        second = pool.submit(run, other, SILENCE, "second")
        assert first.result(timeout=5) == "first"
        assert second.result(timeout=5) == "second"
    assert sf.info(tmp_path / "first/master.wav").frames == len(AUDIO[0])
    assert sf.info(tmp_path / "second/master.wav").frames == 8000


@pytest.mark.parametrize("phase", ["acquire", "prepare", "write"])
def test_interrupted_decompose_releases_its_claim(engine, tmp_path, monkeypatch, phase):
    lock = engine._request_lock

    class InterruptOnAcquire:
        def acquire(self, **kwargs):
            assert lock.acquire(**kwargs)
            raise KeyboardInterrupt

        def release(self):
            lock.release()

    def stop(event):
        if event.stage == phase:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if phase == "acquire":
            patch.setattr(engine, "_request_lock", InterruptOnAcquire())
        with pytest.raises(KeyboardInterrupt):
            engine.decompose(AUDIO, tmp_path / "failed", progress=stop)
    assert not list(tmp_path.iterdir())
    with ThreadPoolExecutor(1) as pool:
        pool.submit(engine.decompose, SILENCE, tmp_path / "retry").result(timeout=3)
    engine.decompose(AUDIO, tmp_path / "same-thread")


def test_constructor_callback_cannot_start_a_partial_instance(engine, tmp_path):
    partial = object.__new__(Decomposer)
    checked = []

    def progress(_):
        with pytest.raises(BvrError, match="初始化"):
            partial.decompose(AUDIO, tmp_path / "unfinished")
        checked.append(True)

    partial.__init__(engine.config, progress=progress)
    assert checked and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "main_pruned,music_first", [(False, False), (True, False), (True, True)]
)
def test_local_phrase_retry_cannot_change_full_background_review(
    engine, tmp_path, monkeypatch, main_pruned, music_first
):
    engine.config = replace(
        engine.config,
        single="all",
        num_speakers=-1,
        enable_music_separation=False,
        enable_event_tracks=True,
    )
    audio = _tone(210, 0.1, 3)
    probes = []
    local_pruned = music_first or not main_pruned

    def classify(samples, rate):
        probes.append(len(samples))
        return {"Speech": 0.97}

    def conventional(x):
        engine._review_pruned_background = (
            main_pruned if len(x) == len(audio) else local_pruned
        )
        if music_first and len(x) == len(audio):
            engine._music_first_state = object()
        return [], np.zeros_like(x), []

    def phrase_probe(e, mixture, candidates, residual):
        # retry_phrases 也会跑常规提取，但局部结果没有通过后续复核。
        e._extract_conventional_speech_tracks(mixture[:16000])
        assert e._review_pruned_background is local_pruned

    # 音乐优先内部做过常规分离时，后续退出音乐路由也不能借用该子任务的标志。
    def clear_music(e, master, mixture, gain, candidates, residual):
        e._music_first_state = None
        return candidates, residual

    engine._semantic = SimpleNamespace(probabilities=classify)
    engine._extract_conventional_speech_tracks = conventional
    monkeypatch.setattr(service, "recover_music_overlap", clear_music)
    monkeypatch.setattr(service, "recover_mono", phrase_probe)
    project = engine.decompose((audio, 16000), tmp_path)
    review = main_pruned and not music_first
    assert ("possible_unresolved_speech_in_background" in project.warnings) is review
    assert probes == ([32000, 32000] if review else [])
    assert not engine._review_pruned_background
