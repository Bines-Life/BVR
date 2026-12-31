"""分轨和逐轨 ASR 的联合入口、发布时机与失败恢复。"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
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
    TimelineProject,
)
from bvr.asr.project import write_project_transcript
from bvr.models import file_sha256


def test_decomposer_releases_recording_buffers_after_error_and_success(tmp_path):
    engine = object.__new__(Decomposer)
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
        path.mkdir()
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
                path.mkdir()
                (path / "partial.wav").touch()
                raise error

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


@pytest.mark.integration
def test_real_pipeline_reuses_models_across_file_pcm_bytes_and_silence(tmp_path):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("requires decomposition models and the local pinned ASR fixture")
    wav = Path(os.environ["BVR_ASR_TEST_WAV"])
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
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
    expected = None
    samples, rate = sf.read(wav, dtype="float32")
    sources = (wav, (samples, rate), sf.read(wav, dtype="int16"), wav.read_bytes())
    for i, source in enumerate(sources):
        output = tmp_path / f"run-{i}"
        result = pipeline.process(source, output)
        assert result == json.loads((output / "timeline.asr.json").read_text("utf-8"))
        assert ".bvr-" not in json.dumps(result)
        assert all((output / t["file"]).is_file() for t in result["tracks"])
        master, master_rate = sf.read(output / "master.wav", dtype="float32")
        assert master_rate == rate
        np.testing.assert_array_equal(master, samples)
        (speech,) = [t for t in result["tracks"] if t["kind"] == "speech"]
        rows = speech["utterances"]
        assert "早上9点至下午5点" in "".join(r["text"] for r in rows)
        if expected is None:
            expected = rows
        assert rows == expected
    silent = pipeline.process((np.zeros(32000, np.float32), 16000), tmp_path / "silent")
    assert not any(t["kind"] == "speech" for t in silent["tracks"])
    assert "asr" in silent["metadata"]
