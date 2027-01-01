"""分轨和逐轨 ASR 的联合入口、发布时机与失败恢复。"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, RLock, local
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr import (
    AudioLoadError,
    BvrError,
    BVRPipeline,
    Decomposer,
    DecompositionConfig,
    ModelError,
    PipelineCancelledError,
    TimelineProject,
)
from bvr.asr.project import write_project_transcript
from bvr.decomposer.publication import publish_project
from bvr.models import MODEL_ASSETS, default_models_dir, file_sha256
from bvr.pipeline import _StopJob
from bvr.progress import ProgressEvent, ProgressStage, ProgressTracker


def test_decomposer_releases_recording_buffers_after_error_and_success(tmp_path):
    engine = object.__new__(Decomposer)
    engine._request_lock = RLock()
    engine._request_thread = local()
    engine._music = model = object()

    def render(source, output_dir, *, source_name, progress):
        engine._music_first_state = object()
        engine._pending_speech_bus = np.ones(32000, np.float32)
        if source == "bad.wav":
            raise ModelError("failed during separation")
        return TimelineProject()

    engine._decompose = render
    with pytest.raises(ModelError):
        engine.decompose("bad.wav", tmp_path)
    assert engine._music_first_state is engine._pending_speech_bus is None
    assert engine.decompose("valid.wav", tmp_path) == TimelineProject()
    assert engine._music_first_state is engine._pending_speech_bus is None
    assert engine._music is model


@pytest.fixture
def engines(monkeypatch):
    """用无语音工程替代模型推理，仍然通过真实的 ASR 工程读写逻辑。"""

    def decompose(source, path, *, source_name):
        assert path.is_dir() and not any(path.iterdir())
        project = TimelineProject(
            source_name=source_name or "audio", warnings=("diagnostic",)
        )
        (path / "timeline.json").write_text(
            json.dumps(project.to_dict()), encoding="utf-8"
        )
        return project

    split = Mock()
    split.return_value.decompose.side_effect = decompose
    asr = Mock()
    recognizer = asr.return_value
    recognizer.language = "auto"
    recognizer.use_itn = True
    recognizer.progress_tracker = None
    recognizer.transcribe_project.side_effect = lambda path: write_project_transcript(
        recognizer, path
    )
    monkeypatch.setattr("bvr.pipeline.Decomposer", split)
    monkeypatch.setattr("bvr.asr.Transcriber", asr)
    return split, asr


def test_reuse_offline_pipeline_and_publish_only_complete_projects(engines, tmp_path):
    split, asr = engines
    pipeline = BVRPipeline(models_dir=tmp_path)
    for index, source in enumerate(((np.zeros(100, np.float32), 16000), b"encoded")):
        output = tmp_path / "nested" / f"job-{index}"

        def transcribe(path, target=output):
            assert not target.exists()
            return write_project_transcript(asr.return_value, path)

        asr.return_value.transcribe_project.side_effect = transcribe
        result = pipeline.process(source, str(output), source_name=output.name)
        assert split.return_value.decompose.call_args.args[0] is source
        assert result == json.loads((output / "timeline.asr.json").read_text("utf-8"))
        base = json.loads((output / "timeline.json").read_text("utf-8"))
        assert base["source_name"] == result["source_name"] == output.name
        assert "asr" not in base["metadata"]
        assert result["metadata"]["asr"]["language"] == "auto"
        assert result["warnings"] == ["diagnostic"]
        assert result["tracks"] == []
        assert ".bvr-" not in json.dumps(result)

    config = DecompositionConfig(auto_download=False)
    split.assert_called_once_with(config, models_dir=tmp_path, gallery_path=None)
    asr.assert_called_once_with(
        models_dir=tmp_path,
        auto_download=False,
        language="auto",
        use_itn=True,
        num_threads=config.num_threads,
        stream_semantic=False,
    )
    asr.return_value.transcribe.assert_not_called()
    assert {p.name for p in output.parent.iterdir()} == {"job-0", "job-1"}


def test_explicit_configuration_is_shared(engines, tmp_path, monkeypatch):
    split, asr = engines
    monkeypatch.setenv("BVR_MODELS_DIR", str(tmp_path))
    cfg = DecompositionConfig(single="speech", num_threads=3, auto_download=True)
    BVRPipeline(cfg, gallery_path="voices.sqlite3", language="zh", use_itn=False)
    split.assert_called_once_with(
        cfg, models_dir=tmp_path, gallery_path="voices.sqlite3"
    )
    asr.assert_called_once_with(
        models_dir=tmp_path,
        auto_download=True,
        num_threads=3,
        language="zh",
        use_itn=False,
        stream_semantic=False,
    )


def test_pipeline_binds_model_root_for_both_stages(engines, tmp_path, monkeypatch):
    split, asr = engines
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    split.side_effect = lambda *a, **kw: monkeypatch.chdir(root)
    BVRPipeline(models_dir="models")
    for stage in (split, asr):
        assert stage.call_args.kwargs["models_dir"] == root.resolve()


@pytest.mark.parametrize(
    ("options", "exc_type"),
    [
        ({"config": DecompositionConfig(single="vocal")}, ValueError),
        ({"config": DecompositionConfig(overwrite=True)}, ValueError),
        ({"language": "invalid"}, ValueError),
        ({"use_itn": "false"}, TypeError),
    ],
)
def test_invalid_options_fail_before_model_loading(engines, options, exc_type):
    with pytest.raises(exc_type):
        BVRPipeline(**options)
    for factory in engines:
        factory.assert_not_called()


@pytest.mark.parametrize("stage", ["decompose", "transcribe", "rename"])
def test_failure_cleans_staging_and_allows_retry(engines, tmp_path, monkeypatch, stage):
    split, asr = engines
    pipeline = BVRPipeline()
    output = tmp_path / "project"
    with monkeypatch.context() as patch:
        if stage == "decompose":
            error = AudioLoadError("invalid input")

            def fail(source, path, *, source_name):
                def render(stage):
                    stage.reserve("partial.wav")
                    raise error

                return publish_project(path, source, overwrite=False, render=render)

            patch.setattr(split.return_value.decompose, "side_effect", fail)
        elif stage == "transcribe":
            error = ModelError("ASR failed")
            patch.setattr(asr.return_value.transcribe_project, "side_effect", error)
        else:
            error = PermissionError("cannot publish")
            patch.setattr(Path, "rename", Mock(side_effect=error))

        with pytest.raises(type(error)) as caught:
            pipeline.process("input.wav", output)
        assert caught.value is error
        assert not list(tmp_path.iterdir())

    pipeline.process("retry.wav", output)
    assert (output / "timeline.asr.json").is_file()


@pytest.mark.parametrize("kind", ["file", "directory", "broken_link"])
def test_existing_output_rejected_before_inference(engines, tmp_path, kind):
    output = tmp_path / "occupied"
    if kind == "file":
        output.write_bytes(b"original")
    elif kind == "directory":
        output.mkdir()
    else:
        try:
            output.symlink_to(tmp_path / "missing", target_is_directory=True)
        except OSError:
            pytest.skip("creating symbolic links is not permitted")
    before = output.lstat()
    with pytest.raises(BvrError, match="输出路径已存在"):
        BVRPipeline().process("sample.wav", output)
    assert output.lstat() == before
    engines[0].return_value.decompose.assert_not_called()


def test_directory_created_during_asr_is_preserved(engines, tmp_path):
    output = tmp_path / "occupied"

    def occupy(path):
        output.mkdir()
        return write_project_transcript(engines[1].return_value, path)

    engines[1].return_value.transcribe_project.side_effect = occupy
    with pytest.raises(BvrError, match="输出路径已存在"):
        BVRPipeline().process("input.wav", output)
    assert list(tmp_path.iterdir()) == [output]
    assert not list(output.iterdir())


@pytest.mark.parametrize("shared", [True, False])
def test_concurrent_jobs_cannot_replace_completed_project(
    engines, tmp_path, monkeypatch, shared
):
    output = tmp_path / "job"
    first = BVRPipeline()
    second = first if shared else BVRPipeline()
    start = Barrier(2, timeout=10)
    if not shared:
        # 让两个独立实例都通过发布前的检查，在 rename 处竞争同一目录。
        publish = Barrier(2, timeout=10)
        rename = Path.rename

        def simultaneous_rename(path, destination):
            publish.wait()
            return rename(path, destination)

        monkeypatch.setattr(Path, "rename", simultaneous_rename)

    def run(pipeline, name):
        start.wait()
        try:
            return pipeline.process("audio.wav", output, source_name=name)
        except BvrError as exc:
            assert "输出路径已存在" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, [first, second], ["a", "b"]))
    (winner,) = [r for r in results if r is not None]
    assert winner == json.loads((output / "timeline.asr.json").read_text("utf-8"))
    assert engines[0].return_value.decompose.call_count == (1 if shared else 2)
    assert list(tmp_path.iterdir()) == [output]


@pytest.fixture
def pipeline_wav():
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("requires decomposition models and the local pinned ASR fixture")
    wav = Path(os.environ["BVR_ASR_TEST_WAV"])
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
    return wav


@pytest.mark.integration
def test_offline_host_with_python_extras_but_no_sepformer_weights(
    tmp_path, monkeypatch, pipeline_wav
):
    root = default_models_dir().resolve()
    cache = tmp_path / "cache"
    for asset in MODEL_ASSETS:
        src = root / asset.filename
        if asset.key.startswith("sepformer_") or not src.is_file():
            continue
        dst = cache / asset.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.symlink_to(src)
        except OSError:
            pytest.skip("model links unavailable")
    monkeypatch.setattr("bvr.decomposer.service.find_spec", lambda _: object())
    pipeline = BVRPipeline(models_dir=cache)
    for name, source in (
        ("speech", pipeline_wav),
        ("silence", (np.zeros(16000), 16000)),
    ):
        output = tmp_path / name
        result = pipeline.process(source, output)
        assert result == json.loads((output / "timeline.asr.json").read_text("utf-8"))
        assert result["metadata"]["separator_device"] is None
        assert all("sepformer" not in model.lower() for model in result["models"])
        messages = [
            w
            for w in result["warnings"]
            if w.startswith("blind_speaker_separation_unavailable:")
        ]
        assert len(messages) == 1 and "bvr models download" in messages[0]
        text = "".join(
            row["text"] for t in result["tracks"] for row in t.get("utterances", [])
        )
        if name == "speech":
            assert "早上9点至下午5点" in text
        else:
            assert not text
    assert not (cache / ".models.lock").exists()
    assert not (cache / "sepformer_libri3mix").exists()


@pytest.mark.integration
def test_real_pipeline_reuses_models_across_file_pcm_bytes_and_silence(
    tmp_path, pipeline_wav
):
    wav = pipeline_wav
    pipeline = BVRPipeline(
        DecompositionConfig(
            auto_download=False,
            single="speech",
            num_speakers=1,
            enable_target_extraction=False,
            enable_blind_speaker_separation=False,
            enable_background_reduction=False,
            identity_review="off",
        )
    )
    for stage in ("speech", "decode"):
        cancel = Event()
        events = []

        def stop(event, stage=stage, cancel=cancel, events=events):
            events.append(event)
            if event.stage == stage:
                cancel.set()

        with pytest.raises(PipelineCancelledError):
            pipeline.process(
                wav, tmp_path / "interrupted", progress=stop, cancel=cancel
            )
        assert events[-1].stage == stage and all(e.fraction < 1 for e in events)
        assert not list(tmp_path.iterdir())

    expected = None
    samples, rate = sf.read(wav, dtype="float32")
    sources = (wav, (samples, rate), sf.read(wav, dtype="int16"), wav.read_bytes())
    for i, source in enumerate(sources):
        output = tmp_path / f"run-{i}"
        events = []
        result = pipeline.process(source, output, progress=events.append)
        values = [event.fraction for event in events]
        assert values == sorted(values) and values.count(1.0) == 1
        assert events[-1].stage == "publish"
        assert result == json.loads((output / "timeline.asr.json").read_text("utf-8"))
        assert ".bvr-" not in json.dumps(result)
        assert all((output / t["file"]).is_file() for t in result["tracks"])
        master, master_rate = sf.read(output / "master.wav", dtype="float32")
        assert master_rate == rate
        np.testing.assert_array_equal(master, samples)
        (speech,) = [t for t in result["tracks"] if t["kind"] == "speech"]
        assert result["metadata"]["requested_num_speakers"] == 1
        assert "speech_track_count_differs_from_request" not in result["warnings"]
        rows = speech["utterances"]
        assert "早上9点至下午5点" in "".join(r["text"] for r in rows)
        if expected is None:
            expected = rows
        assert rows == expected
    silent = pipeline.process((np.zeros(32000, np.float32), 16000), tmp_path / "silent")
    assert not any(t["kind"] == "speech" for t in silent["tracks"])
    assert "asr" in silent["metadata"]
    assert silent["metadata"]["requested_num_speakers"] == 1
    assert silent["warnings"].count("speech_track_count_differs_from_request") == 1


def linked_parent(tmp_path):
    local = tmp_path / "local"
    real = tmp_path / "real"
    local.mkdir()
    (real / "child").mkdir(parents=True)
    alias = local / "alias"
    try:
        alias.symlink_to(Path("..") / "real" / "child", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    return local, real, alias


@pytest.mark.parametrize("failure", [False, True])
def test_link_then_parent_is_resolved_once_for_staging_and_cleanup(
    engines, tmp_path, monkeypatch, failure
):
    local, real, alias = linked_parent(tmp_path)
    monkeypatch.chdir(local)
    original = engines[0].return_value.decompose.side_effect

    def inspect(source, path, *, source_name):
        assert source == Path("input.wav").absolute()
        assert path.parent.is_dir() and path.parent.parent.samefile(real)
        monkeypatch.chdir(real / "child")
        return original(source, path, source_name=source_name)

    engines[0].return_value.decompose.side_effect = inspect
    target = Path("alias") / ".." / "新工程"
    if failure:
        engines[1].return_value.transcribe_project.side_effect = ModelError("failed")
        with pytest.raises(ModelError, match="failed"):
            BVRPipeline().process("input.wav", target)
        assert not (real / "新工程").exists()
    else:
        result = BVRPipeline().process("input.wav", target)
        # Win32 的原生 open/samefile 会先折叠 ..，按链接的真实父级读回。
        parent = alias.resolve(strict=True).parent if os.name == "nt" else alias / ".."
        output = parent / "新工程"
        assert output.samefile(real / "新工程")
        assert json.loads((output / "timeline.asr.json").read_text("utf-8")) == result
    assert not list(real.glob(".bvr-*")) and list(local.iterdir()) == [alias]


@pytest.mark.parametrize("restore", [False, True])
def test_parent_alias_cannot_redirect_publication(engines, tmp_path, restore):
    local, real, alias = linked_parent(tmp_path)
    other = tmp_path / "other"
    (other / "child").mkdir(parents=True)
    occupied = other / "project"
    occupied.mkdir()
    note = occupied / "user.txt"
    note.write_bytes(b"keep")
    target = alias / ".." / "project"

    def redirect(path):
        alias.unlink()
        alias.symlink_to(other / "child", target_is_directory=True)
        result = write_project_transcript(engines[1].return_value, path)
        if restore:
            alias.unlink()
            alias.symlink_to(real / "child", target_is_directory=True)
        return result

    engines[1].return_value.transcribe_project.side_effect = redirect
    if restore:
        BVRPipeline().process("input.wav", target)
        output = alias.resolve(strict=True).parent / "project" if os.name == "nt" else target
        assert output.samefile(real / "project")
        assert (output / "timeline.asr.json").is_file()
    else:
        with pytest.raises(BvrError, match="已更改"):
            BVRPipeline().process("input.wav", target)
        assert not (real / "project").exists()
    assert list(occupied.iterdir()) == [note] and note.read_bytes() == b"keep"
    assert not (local / "project").exists()
    assert not list(real.glob(".bvr-*")) and not list(local.glob(".bvr-*"))


@pytest.mark.parametrize("entry", ["parent", "temporary", "project"])
def test_replaced_staging_directories_are_never_cleaned(
    engines, tmp_path, entry, caplog
):
    parent = tmp_path / "jobs"
    output = parent / "project"
    moved = tmp_path / "moved"
    protected = []

    def replace(path):
        result = write_project_transcript(engines[1].return_value, path)
        root = {
            "parent": path.parent.parent,
            "temporary": path.parent,
            "project": path,
        }[entry]
        root.rename(moved)
        path.mkdir(parents=True)
        note = path / "unrelated.txt"
        note.write_bytes(b"private")
        protected.append(note)
        return result

    engines[1].return_value.transcribe_project.side_effect = replace
    with pytest.raises(BvrError, match="已更改"):
        BVRPipeline().process("input.wav", output)
    assert protected[0].read_bytes() == b"private"
    assert moved.is_dir() and not output.exists()
    assert "跳过清理" in caplog.text and str(parent.resolve()) in caplog.text


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_exception_after_project_rename_restores_unpublished_state(
    engines, tmp_path, monkeypatch, error
):
    output = tmp_path / "project"
    original = Path.rename

    def interrupted(path, target):
        result = original(path, target)
        if target.name == output.name and target.parent.samefile(tmp_path):
            raise error("after rename")
        return result

    monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises(error, match="after rename"):
        BVRPipeline().process("input.wav", output)
    assert not list(tmp_path.iterdir())


def test_reserved_and_linked_final_components_blocked_before_decoding(
    engines, tmp_path
):
    local, real, alias = linked_parent(tmp_path)
    pipeline = BVRPipeline()
    for path in [Path(tmp_path.anchor), local / ".", local / "missing" / "..", alias]:
        with pytest.raises(BvrError):
            pipeline.process("input.wav", path)
    assert alias.samefile(real / "child")
    assert not (local / "missing").exists()
    engines[0].return_value.decompose.assert_not_called()


@pytest.mark.parametrize("stage", ["render", "handoff", "interrupt", "unknown"])
def test_ownership_checked_before_and_during_decomposition(
    engines, tmp_path, caplog, stage
):
    split, asr = engines
    output = tmp_path / "job"
    protected = []

    def decompose(source, path, *, source_name):
        def replace():
            if stage != "unknown":
                path.rename(tmp_path / "moved")
                path.mkdir()
            note = path / "user.wav"
            note.write_bytes(b"keep")
            protected.append(note)

        def render(staged):
            staged.reserve("timeline.json").write_bytes(b"{}")
            if stage in ("render", "unknown"):
                replace()
            return TimelineProject()

        result = publish_project(path, source, overwrite=False, render=render)
        replace()
        if stage == "interrupt":
            raise KeyboardInterrupt("stop")
        return result

    split.return_value.decompose.side_effect = decompose
    with pytest.raises(KeyboardInterrupt if stage == "interrupt" else BvrError):
        BVRPipeline().process("sample.wav", output)
    asr.return_value.transcribe_project.assert_not_called()
    assert protected[0].read_bytes() == b"keep"
    assert not output.exists() and "跳过清理" in caplog.text


@pytest.fixture
def reporting(engines):
    split, asr = (m.return_value for m in engines)
    render = split.decompose.side_effect
    write = asr.transcribe_project.side_effect

    def decompose(*a, progress=None, **kw):
        if progress is not None:
            progress(ProgressEvent("prepare", "准备", 0.0))
            progress(ProgressEvent("speech", "对白", 0.5, "分轨中", True))
        result = render(*a, **kw)
        if progress is not None:
            progress(ProgressEvent("write", "已暂存", 1.0))
        return result

    def transcribe(path, *, progress=None):
        if progress is not None:
            progress(ProgressEvent("decode", "识别", 0.08))
        result = write(path)
        if progress is not None:
            progress(ProgressEvent("decode", "已暂存", 1.0))
        return result

    split.decompose.side_effect = decompose
    asr.transcribe_project.side_effect = transcribe
    return split, asr


def test_long_background_review_cancels_before_last_window_and_retries(
    reporting, tmp_path, monkeypatch
):
    pipeline = BVRPipeline()
    engine = pipeline._decomposer = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False)
    engine._request_lock, engine._request_thread = RLock(), local()
    engine._progress_callback = None
    engine._semantic = Mock()
    calls = 0
    cancel = Event()
    clock = Mock()
    clock.monotonic.side_effect = lambda: calls * 0.025
    monkeypatch.setattr("bvr.progress.time", clock)
    monkeypatch.setattr("bvr.decomposer.background_rendering.time", clock)

    def predict(*args):
        nonlocal calls
        calls += 1
        if calls == 5:
            cancel.set()
        return {"Speech": 0.01}

    def render(source, stage, name):
        project = TimelineProject(source_name="recording")
        stage.reserve("timeline.json").write_text(
            json.dumps(project.to_dict()), encoding="utf-8"
        )
        engine._review_pruned_background = True
        engine._progress_start("write")
        assert not engine._export_has_speech(source[0], source[1], 1, 0)
        return project

    engine._semantic.probabilities.side_effect = predict
    engine._render_project = render
    source = np.full(30 * 16000 + 1, 0.04, dtype="f"), 16000
    out = tmp_path / "output"
    events = []
    with pytest.raises(PipelineCancelledError):
        pipeline.process(source, out, progress=events.append, cancel=cancel)
    assert 5 <= calls < 9
    assert not any(tmp_path.iterdir())
    assert not engine._review_pruned_background
    reporting[1].transcribe_project.assert_not_called()
    assert not any(e.fraction == 1.0 for e in events)

    previous = calls
    cancel.clear()
    events.clear()
    pipeline.process(source, out, progress=events.append, cancel=cancel)
    assert calls - previous == 31  # 包含最后不足一秒的时间格
    assert 2 < sum(e.busy and e.stage == "write" for e in events) < 20
    fractions = [e.fraction for e in events]
    assert fractions == sorted(fractions) and fractions.count(1.0) == 1
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize(
    ("direct", "fault"),
    [
        (False, None),  # 由第一次宽带推理触发取消
        (False, BvrError("callback")),
        (False, RuntimeError("callback")),
        (False, ValueError("callback")),
        (False, OSError("callback")),
        (False, BrokenPipeError("callback")),
        (False, KeyboardInterrupt()),
        (True, BvrError("callback")),
        (True, RuntimeError("callback")),
        (True, KeyboardInterrupt()),
    ],
)
def test_recursive_review_stops_before_next_model_and_retries(
    reporting, tmp_path, monkeypatch, direct, fault
):
    from bvr.decomposer import four_dialogue, mono_consensus

    pipeline = BVRPipeline()
    engine = pipeline._decomposer = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False)
    engine._request_lock, engine._request_thread = RLock(), local()
    engine._progress_callback = engine._music_first_state = None
    engine._semantic, engine._diarizer = object(), object()
    engine._wideband, engine._blind_separator = Mock(), Mock()
    cancel = Event()
    events = []
    target = tmp_path / "out"
    source = np.full(32000, 0.05, dtype="f"), 16000
    guides = [Mock(audio=source[0] / 4, identity_ambiguous=False, speaker_id=None)] * 3
    fallback = Mock(return_value=None)
    monkeypatch.setattr(mono_consensus, "consistent_role", lambda *args: False)
    monkeypatch.setattr(four_dialogue, "consistent_role", lambda *args: True)
    monkeypatch.setattr(mono_consensus, "crowded_dialogue", fallback)

    def render(actual, stage, name):
        engine._progress_start("speech")
        engine._progress_update("speech", 0.82, "复核前")
        mono_consensus.recover_mono(engine, actual[0], guides, actual[0] / 4)
        project = TimelineProject(source_name="recording")
        stage.reserve("timeline.json").write_text(
            json.dumps(project.to_dict()), encoding="utf-8"
        )
        return project

    engine._render_project = render
    if fault is None:
        engine._wideband.separate.side_effect = lambda wave: cancel.set()
    else:
        engine._wideband.separate.return_value = None

    def report(event):
        events.append(event)
        if event.busy:
            assert event.stage == "speech"
            with pytest.raises(BvrError):
                engine.decompose(source, tmp_path / "inner")
            if fault is not None:
                raise fault

    with pytest.raises(PipelineCancelledError if fault is None else type(fault)) as exc:
        if direct:
            engine.decompose(source, target, progress=report)
        else:
            pipeline.process(source, target, progress=report, cancel=cancel)
    if fault is not None:
        assert exc.value is fault
    assert engine._wideband.separate.call_count == int(fault is None)
    engine._blind_separator.separate.assert_not_called()
    fallback.assert_not_called()
    reporting[1].transcribe_project.assert_not_called()
    assert engine._progress_tracker is None and not any(tmp_path.iterdir())
    assert events[-1].busy and events[-2].fraction == events[-1].fraction < 1

    cancel.clear()
    events.clear()
    engine._wideband.separate.side_effect = None
    engine._wideband.separate.return_value = None
    engine._blind_separator.separate.return_value = None
    pipeline.process(source, target, progress=events.append, cancel=cancel)
    engine._blind_separator.separate.assert_called_once()
    fallback.assert_called_once()
    assert sum(e.busy and e.stage == "speech" for e in events) == 2
    assert sum(e.fraction == 1 for e in events) == 1
    assert list(tmp_path.iterdir()) == [target]


def test_pipeline_progress_only_completes_after_publish(reporting, tmp_path):
    pipeline = BVRPipeline()
    target = tmp_path / "ready"
    events, visible = [], []
    cancel = Event()

    def report(event):
        events.append(event)
        if event.fraction < 1:
            assert not target.exists()
            with pytest.raises(BvrError, match="重入"):
                pipeline.process("sample.wav", tmp_path / "inner")
        else:
            visible.append(
                json.loads((target / "timeline.asr.json").read_text("utf-8"))
            )
            cancel.set()
            raise RuntimeError("display failed")

    result = pipeline.process("sample.wav", target, progress=report, cancel=cancel)
    assert visible == [result]
    assert [e.stage for e in events] == ["prepare", "speech", "decode", "publish"]
    assert [e.fraction for e in events] == [0.0, 0.4, 0.8144, 1.0]
    assert events[1].busy and events[1].detail == "分轨中"
    assert list(tmp_path.iterdir()) == [target]
    assert pipeline.process("sample.wav", tmp_path / "next") == result
    assert len(events) == 4


@pytest.mark.parametrize("stage", ["prepare", "speech", "decode"])
@pytest.mark.parametrize("failure", ["cancel", "exception"])
def test_pipeline_callback_failure_or_cancellation_allows_retry(
    reporting, tmp_path, stage, failure
):
    pipeline = BVRPipeline()
    target = tmp_path / "target"
    cancel = Event()
    seen = []

    def report(event):
        seen.append(event)
        if event.stage == stage:
            if failure == "cancel":
                cancel.set()
            else:
                raise ValueError("display failed")

    with pytest.raises(PipelineCancelledError if failure == "cancel" else ValueError):
        pipeline.process("sample.wav", target, progress=report, cancel=cancel)
    assert seen[-1].stage == stage
    assert not any(e.fraction == 1 for e in seen)
    assert not list(tmp_path.iterdir())
    if stage != "decode":
        reporting[1].transcribe_project.assert_not_called()
    cancel.clear()
    pipeline.process("sample.wav", target, cancel=cancel)
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("stage", ["split", "asr"])
def test_callback_failure_remains_fatal_even_when_child_catches_it(
    reporting, tmp_path, stage
):
    split, asr = reporting
    method = split.decompose if stage == "split" else asr.transcribe_project
    original = method.side_effect

    def ignore(*a, progress, **kw):
        with pytest.raises(_StopJob):
            progress(ProgressEvent("speech" if stage == "split" else "decode", "", 0.2))
        return original(*a, **kw)

    method.side_effect = ignore
    with pytest.raises(OSError, match="display failed"):
        BVRPipeline().process(
            "in.wav",
            tmp_path / "out",
            progress=Mock(side_effect=OSError("display failed")),
        )
    assert not list(tmp_path.iterdir())


def test_waiting_request_can_cancel_before_holder_finishes(reporting, tmp_path):
    pipeline = BVRPipeline()
    started, release, cancel, queued = Event(), Event(), Event(), Event()
    target = tmp_path / "unused" / "cancelled"

    def hold(event):
        if event.stage == "speech":
            started.set()
            assert release.wait(5)

    def enqueue():
        queued.set()
        pipeline.process("in.wav", target, cancel=cancel)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(
            pipeline.process, "in.wav", tmp_path / "done", progress=hold
        )
        try:
            assert started.wait(3)
            next_job = pool.submit(enqueue)
            assert queued.wait(2)
            cancel.set()
            with pytest.raises(PipelineCancelledError):
                next_job.result(timeout=2)
            assert not first.done()
        finally:
            release.set()
        first.result(timeout=3)
    with pytest.raises(PipelineCancelledError):
        pipeline.process("in.wav", target, cancel=cancel)
    assert not target.parent.exists()
    assert reporting[0].decompose.call_count == 1


@pytest.mark.parametrize("stage", ["split", "asr"])
def test_cancel_without_progress_at_child_return(reporting, tmp_path, stage):
    split, asr = reporting
    method = split.decompose if stage == "split" else asr.transcribe_project
    original = method.side_effect
    cancel = Event()

    def finish(*a, **kw):
        result = original(*a, **kw)
        cancel.set()
        return result

    method.side_effect = finish
    with pytest.raises(PipelineCancelledError):
        BVRPipeline().process("in.wav", tmp_path / "cancelled", cancel=cancel)
    assert not list(tmp_path.iterdir())


def test_publish_failure_has_no_completion_event(reporting, tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(
        "bvr.pipeline._publish_new", Mock(side_effect=OSError("disk full"))
    )
    with pytest.raises(OSError, match="disk full"):
        BVRPipeline().process("in.wav", tmp_path / "target", progress=events.append)
    assert events and not any(e.fraction == 1 for e in events)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [{"cancel": True}, {"progress": []}])
def test_invalid_job_controls_rejected_before_inference(engines, tmp_path, args):
    with pytest.raises(TypeError):
        BVRPipeline().process("in.wav", tmp_path / "target", **args)
    engines[0].return_value.decompose.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("phase", ["prepare", "decode"])
@pytest.mark.parametrize("failure", [ValueError, OSError, BrokenPipeError, ModelError])
@pytest.mark.parametrize("secondary", [False, True])
def test_real_tracker_aborts_on_first_callback_failure(
    reporting, tmp_path, phase, failure, secondary
):
    split, asr = reporting
    method = split.decompose if phase == "prepare" else asr.transcribe_project
    continued = Mock()
    problem = failure("callback")

    def render(*args, progress, **kwargs):
        tracker = ProgressTracker(progress, (ProgressStage(phase, "处理中", 1),))
        try:
            tracker.start(phase)
        except Exception:
            if secondary:
                raise ModelError("secondary")
            raise
        continued()
        raise AssertionError("continued after failed progress")

    def report(event):
        if event.stage == phase:
            raise problem

    method.side_effect = render
    with pytest.raises(failure) as error:
        BVRPipeline().process("in.wav", tmp_path / "target", progress=report)
    assert error.value is problem
    continued.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_interrupt_just_after_claiming_pipeline_releases_owner(
    engines, tmp_path, monkeypatch
):
    pipeline = BVRPipeline()
    lock = pipeline._lock

    class InterruptOnAcquire:
        def acquire(self, **kwargs):
            assert lock.acquire(**kwargs)
            raise KeyboardInterrupt

        def release(self):
            lock.release()

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "_lock", InterruptOnAcquire())
        with pytest.raises(KeyboardInterrupt):
            pipeline.process("sample.wav", tmp_path / "job")
    assert not list(tmp_path.iterdir())

    # 同一线程可以再次取得 RLock，必须另起线程才能发现未释放的锁。
    def probe():
        if not lock.acquire(timeout=1.0):
            return False
        lock.release()
        return True

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(probe).result(timeout=2)
    pipeline.process("sample.wav", tmp_path / "job")


@pytest.mark.parametrize("bad", ["ordinary/..", "missing/..", "hidden", "loop"])
def test_automatic_parent_creation_cannot_validate_an_inaccessible_path(
    engines, tmp_path, bad
):
    (tmp_path / "ordinary").write_text("file")
    prefix = tmp_path / bad
    if bad in {"hidden", "loop"}:
        try:
            prefix.symlink_to(
                "missing/.." if bad == "hidden" else "loop", target_is_directory=True
            )
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
    handler = BVRPipeline()
    with pytest.raises(BvrError):
        handler.process("source.wav", prefix / "new" / "job")
    with pytest.raises(AudioLoadError):
        handler.process(prefix / "source.wav", tmp_path / "missing" / "job")
    engines[0].return_value.decompose.assert_not_called()
    assert not (tmp_path / "missing").exists()
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("raw", ["", "bad\0name", "~/job"])
def test_invalid_paths_preserve_cancel_and_original_workdir(
    engines, tmp_path, monkeypatch, raw
):
    monkeypatch.chdir(tmp_path)
    handler = BVRPipeline()
    if raw.startswith("~"):
        expanduser = Path.expanduser

        def no_home(path):
            if str(path).startswith("~"):
                raise RuntimeError("home unavailable")
            return expanduser(path)

        monkeypatch.setattr(Path, "expanduser", no_home)
    cancel = Event()
    cancel.set()
    with pytest.raises(PipelineCancelledError):
        handler.process(raw, raw, cancel=cancel)
    with pytest.raises(BvrError):
        handler.process("source.wav", raw)
    for path in [raw, "source.wav/", "source.wav/."]:
        with pytest.raises(AudioLoadError):
            handler.process(path, "nested/new")
    assert not list(tmp_path.iterdir())
    engines[0].return_value.decompose.assert_not_called()


def test_linked_audio_cannot_be_fixed_by_creating_output_parent(engines, tmp_path):
    original = tmp_path / "source.wav"
    original.write_bytes(b"keep")
    alias = tmp_path / "link.wav"
    try:
        alias.symlink_to("missing/../source.wav")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(AudioLoadError):
        BVRPipeline().process(alias, tmp_path / "missing" / "new")
    engines[0].return_value.decompose.assert_not_called()
    assert original.read_bytes() == b"keep"
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("change", ["swap_tracks", "extra_file", "swap_manifest"])
def test_only_handed_off_files_are_cleaned_after_asr_changes(
    reporting, tmp_path, caplog, change, abort
):
    render = reporting[0].decompose.side_effect

    def decompose(source, path, **kwargs):
        project = render(source, path, **kwargs)
        (path / "tracks").mkdir()
        return project

    reporting[0].decompose.side_effect = decompose
    protected = []

    def replace(event):
        if event.stage != "decode" or protected:
            return
        stage = next(tmp_path.glob(".bvr-*/project"))
        tracks = stage / "tracks"
        note = tracks / "private"
        if change == "swap_tracks":
            tracks.rename(tmp_path / "moved")
            tracks.mkdir()
        elif change == "swap_manifest":
            note = stage / "timeline.json"
            note.rename(tmp_path / "original")
        note.write_bytes(b"private")
        protected.append(note)
        if abort:
            raise RuntimeError("cancel")

    output = tmp_path / "out"
    handler = BVRPipeline()
    with pytest.raises(RuntimeError if abort else BvrError):
        handler.process("source.wav", output, progress=replace)
    assert "跳过清理" in caplog.text and not output.exists()
    assert protected[0].read_bytes() == b"private"
    handler.process("retry.wav", output)
    assert (output / "timeline.asr.json").exists()


@pytest.mark.integration
def test_explicit_single_voice_pipeline_slices_vad_without_separation(
    tmp_path, pipeline_wav
):
    cfg = DecompositionConfig(
        auto_download=False,
        single="speech",
        num_speakers=1,
        enable_diarization=False,
        enable_blind_speaker_separation=False,
        enable_target_extraction=False,
    )
    engine = BVRPipeline(cfg)
    pcm, rate = sf.read(pipeline_wav, dtype="float32")
    for name, samples in (("mono", pcm), ("inverted", np.column_stack((pcm, -pcm)))):
        root = tmp_path / name
        result = engine.process((samples, rate), root)
        meta = result["metadata"]
        assert meta["separation_route"] == "silero:single_speaker"
        assert meta["speakers_extracted"] == 1
        (voice,) = [t for t in result["tracks"] if t["kind"] == "speech"]
        assert voice["speaker_id"] is None
        assert voice["render_mode"] == "region_slice"
        assert set(voice["models"]) == {"silero-vad", "eres2net_base"}
        assert any("single speaker specified by caller" in n for n in voice["notes"])
        assert "早上9点至下午5点" in "".join(u["text"] for u in voice["utterances"])
        for part in (*voice["clips"], *voice["utterances"]):
            assert 0 <= part["start_ms"] < part["end_ms"] <= result["duration_ms"]
        tracks = [
            sf.read(root / t["file"], dtype="float32")[0]
            for t in result["tracks"]
            if t["kind"] != "master"
        ]
        np.testing.assert_allclose(sum(tracks), pcm, atol=5e-7)
    for name, samples in [
        ("silent", np.zeros_like(pcm)),
        ("short", np.pad(pcm[16500:18500], 6400)),
    ]:
        result = engine.process((samples, rate), tmp_path / name)
        assert result["metadata"]["speakers_extracted"] == 0
        assert not any(t["kind"] == "speech" for t in result["tracks"])
