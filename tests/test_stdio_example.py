"""跨语言宿主示例的协议、模型生命周期和逐流隔离。"""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from bvr.asr import SpeechActivity, SpeechSpan, TimedToken, Utterance
from bvr.examples import stdio


def _worker():
    return stdio._Worker(
        argparse.Namespace(
            models_dir="cache", language="en", min_speaker_track_seconds=0.30
        )
    )


def _exchange(worker, *requests):
    data = b"".join(
        (q if isinstance(q, bytes) else json.dumps(q, ensure_ascii=False).encode())
        + b"\n"
        for q in requests
    )
    reply = io.BytesIO()
    stdio._serve(worker, io.BytesIO(data), reply)
    return [json.loads(line) for line in reply.getvalue().splitlines()]


def test_malformed_lines_and_shutdown_do_not_load_models(monkeypatch):
    monkeypatch.setattr(stdio, "Transcriber", Mock(side_effect=AssertionError))
    monkeypatch.setattr(stdio, "BVRPipeline", Mock(side_effect=AssertionError))
    errors = [
        b"\xff",
        b"",
        b"{",
        b"[]",
        b'{"method":"shutdown","method":"shutdown"}',
        b'{"id":NaN}',
        b'{"id":Infinity}',
        b'{"id":1e400}',
        b'{"id":' + b"9" * 6000 + b"}",
        rb'{"id":"\ud800","method":"shutdown"}',
        {"id": True, "method": "shutdown"},
        {"method": "stream_open", "stream_id": False},
        {"method": "stream_open", "stream_id": " "},
        {"method": "transcribe", "audio": 1},
        {"method": "transcribe", "audio": "raw", "encoding": "pcm"},
        {"method": "process", "audio": "x", "output_dir": "old", "overwrite": True},
        {"method": "process", "audio": "x", "output_dir": "old", "num_speakers": 2},
        {"method": "transcribe_project", "project": "x", "write": True},
    ]
    replies = _exchange(_worker(), *errors, {"id": "结束", "method": "shutdown"}, {})
    assert len(replies) == len(errors) + 1
    assert all(not row["ok"] and len(row["error"]) < 100 for row in replies[:-1])
    assert replies[-1] == {"id": "结束", "ok": True}
    stdio.Transcriber.assert_not_called()
    stdio.BVRPipeline.assert_not_called()


def test_lazy_offline_engines_and_no_sensitive_error_echo(monkeypatch):
    secret = "audio payload" * 5000
    asr, pipeline = Mock(), Mock()
    asr.return_value.transcribe.side_effect = [RuntimeError(secret), ()]
    manifest = {
        "tracks": [],
        "metadata": {"requested_num_speakers": 2},
        "warnings": ["speech_track_count_differs_from_request"],
    }
    asr.return_value.transcribe_project.return_value = manifest
    pipeline.return_value.process.return_value = {"tracks": []}
    monkeypatch.setattr(stdio, "Transcriber", asr)
    monkeypatch.setattr(stdio, "BVRPipeline", pipeline)
    worker = _worker()
    audio = {"audio": base64.b64encode(b"file").decode(), "encoding": "base64"}
    failed, valid, project = _exchange(
        worker,
        {"id": 3, "method": "transcribe", **audio},
        {"method": "transcribe", "audio": "voice.wav"},
        {"method": "transcribe_project", "project": "folder"},
    )
    assert failed == {"id": 3, "ok": False, "error": "RuntimeError"}
    assert valid == {"id": None, "ok": True, "result": []} and project["ok"]
    assert project["result"] == manifest
    asr.assert_called_once_with(models_dir="cache", language="en", auto_download=False)
    assert asr.return_value.transcribe.call_args_list[0].args == (b"file",)
    asr.return_value.transcribe_project.assert_called_once_with("folder", write=False)
    pipeline.assert_not_called()
    for target in ("one", "two"):
        (result,) = _exchange(
            worker,
            {"method": "process", **audio, "output_dir": target, "source_name": "原音"},
        )
        assert result["ok"]
        pipeline.return_value.process.assert_called_with(
            b"file", target, source_name="原音"
        )
    pipeline.assert_called_once()
    cfg = pipeline.call_args.args[0]
    assert cfg.num_speakers == -1
    assert not cfg.auto_download and cfg.min_speaker_track_seconds == 0.30
    assert pipeline.call_args.kwargs == {"language": "en", "models_dir": "cache"}


def test_review_only_accepts_project_before_loading_models(monkeypatch):
    monkeypatch.setattr(stdio, "Transcriber", Mock(side_effect=AssertionError))
    monkeypatch.setattr(stdio, "BVRPipeline", Mock(side_effect=AssertionError))
    base = {"method": "review_uncovered_speech"}
    invalid = [base] + [
        {**base, "project": value} for value in (None, False, 1, [], " ", "x\x00")
    ]
    extras = {
        "write": False,
        "clips": [],
        "audio": "x",
        "encoding": "path",
        "language": "zh",
        "speaker_id": None,
        "stream_id": 1,
        "offset_ms": 0,
        "quiet_vad": False,
        "models_dir": "other",
    }
    invalid.extend({**base, "project": "x", k: v} for k, v in extras.items())
    replies = _exchange(_worker(), *invalid)
    assert len(replies) == len(invalid) and all(not r["ok"] for r in replies)
    stdio.Transcriber.assert_not_called()
    stdio.BVRPipeline.assert_not_called()


def test_review_returns_unassigned_candidates_and_isolates_errors(monkeypatch):
    engine, pipeline = Mock(), Mock()
    monkeypatch.setattr(stdio, "Transcriber", engine)
    monkeypatch.setattr(stdio, "BVRPipeline", pipeline)
    candidate = Utterance("bg", None, 5101, 5421, "好", "zh", (TimedToken("好", 5201),))
    path = "子目录/../工程/timeline.json"
    review = engine.return_value.review_uncovered_speech
    review.side_effect = [RuntimeError(path), (candidate,), ()]
    request = {"method": "review_uncovered_speech", "project": path}
    worker = _worker()
    live = worker.streams["a"] = Mock()
    replies = _exchange(worker, *({**request, "id": i} for i in range(3)))
    assert replies == [
        {"id": 0, "ok": False, "error": "RuntimeError"},
        {"id": 1, "ok": True, "result": [candidate.to_dict()]},
        {"id": 2, "ok": True, "result": []},
    ]
    engine.assert_called_once_with(
        models_dir="cache", language="en", auto_download=False
    )
    assert engine.return_value.method_calls == [call.review_uncovered_speech(path)] * 3
    assert worker.streams == {"a": live} and not live.mock_calls
    pipeline.assert_not_called()


def test_interleaved_streams_reject_duplicates_and_preserve_valid_state():
    first, second = Mock(), Mock()
    first.activity = SpeechActivity(spans=(SpeechSpan(59, 59),))
    first.accept.return_value = first.flush.return_value = ()
    worker = _worker()
    worker.asr = Mock()
    worker.asr.open_stream.side_effect = [first, second]
    start = {"method": "stream_open", "stream_id": 7, "offset_ms": 59}
    accept = {"method": "stream_accept", "stream_id": 7}
    replies = _exchange(
        worker,
        start,
        {**start, "stream_id": "7"},
        start,
        {**accept, "pcm": "@@@"},
        {**accept, "pcm": "eA=="},
        {**accept, "pcm": "AIAAAg=="},
        {"method": "stream_cancel", "stream_id": "7"},
        {"method": "stream_flush", "stream_id": "7"},
        {"method": "stream_flush", "stream_id": 7},
        {**accept, "pcm": "AAA="},
    )
    assert [r["ok"] for r in replies] == [
        True,
        True,
        False,
        False,
        False,
        True,
        True,
        False,
        True,
        False,
    ]
    assert first.accept.call_count == 1
    assert first.accept.call_args.args[0].tolist() == [-32768, 512]
    second.flush.assert_not_called()
    assert not worker.streams
    for index in (5, 8):
        activity = replies[index]["activity"]
        assert activity["contains_speech"] and activity["speech_ms"] == 0
        assert activity["spans"] == [{"start_ms": 59, "end_ms": 59}]


@pytest.mark.parametrize("method", ["stream_accept", "stream_flush"])
def test_model_failure_ends_only_the_affected_stream(method):
    failed, other = Mock(), Mock()
    failed.accept.side_effect = failed.flush.side_effect = RuntimeError("private")
    worker = _worker()
    worker.streams = {"a": failed, "b": other}
    request = {"method": method, "stream_id": "a"}
    if method == "stream_accept":
        request["pcm"] = "AAA="
    (reply,) = _exchange(worker, request)
    assert not reply["ok"] and "private" not in reply["error"]
    assert worker.streams == {"b": other}


def test_unsupported_fields_cannot_expand_audio_scope_or_change_stream_state():
    worker = _worker()
    worker.asr, worker.pipeline = Mock(), Mock()
    stream = Mock()
    stream.activity = SpeechActivity()
    stream.accept.return_value = stream.flush.return_value = ()
    worker.streams["s"] = stream
    accept = {"method": "stream_accept", "stream_id": "s", "pcm": "AAA="}
    rejected = [
        {"method": "transcribe", "audio": "a.wav", "clips": []},
        {"method": "process", "audio": "b.wav", "output_dir": "new", "quiet_vad": True},
        {"method": "transcribe_project", "project": "folder", "clips": []},
        {"method": "stream_open", "stream_id": "new", "quiet_vad": False},
        {**accept, "channels": 2},
        {**accept, "sample_rate": 8000},
        {**accept, "format": "f32"},
        {"method": "stream_cancel", "stream_id": "s", "private-key": "payload"},
        {"method": "stream_flush", "stream_id": "s", "pcm": "AAA="},
        {"method": "shutdown", "force": False},
    ]
    replies = _exchange(
        worker, *rejected, accept, {"method": "stream_flush", "stream_id": "s"}
    )
    assert len(replies) == len(rejected) + 2
    assert all(r["error"] == "请求含此方法不支持的字段" for r in replies[:-2])
    assert all(r["ok"] for r in replies[-2:])
    assert not worker.asr.mock_calls and not worker.pipeline.mock_calls
    assert stream.accept.call_count == stream.flush.call_count == 1


def test_transport_failure_does_not_attempt_a_second_response():
    sink = Mock()
    sink.flush.side_effect = BrokenPipeError()
    with pytest.raises(BrokenPipeError):
        stdio._serve(_worker(), io.BytesIO(b"{}\n{}\n"), sink)
    assert sink.write.call_count == sink.flush.call_count == 1


def test_native_and_python_output_cannot_pollute_protocol(tmp_path):
    code = """
import os
from bvr.examples import stdio
class Noisy:
    def __init__(self, **kwargs):
        os.write(1, b'native-log\\n')
        print("python-log")
    def transcribe(self, *args, **kwargs):
        return []
stdio.Transcriber = Noisy
raise SystemExit(stdio.main())
"""
    result = subprocess.run(
        [sys.executable, "-u", "-c", code],
        env={
            **os.environ,
            "PYTHONIOENCODING": "ascii",
            "PYTHONPATH": str(Path(stdio.__file__).resolve().parents[2]),
        },
        cwd=tmp_path,
        input='{"id":"测试","method":"transcribe","audio":"音频"}\n'.encode(),
        capture_output=True,
        timeout=45,
        check=True,
    )
    assert b"native-log" in result.stderr and b"python-log" in result.stderr
    assert json.loads(result.stdout) == {"id": "测试", "ok": True, "result": []}


def test_echo_flag_is_local_to_transcribe_and_checked_before_model_loading(monkeypatch):
    worker = _worker()
    engine = Mock()
    monkeypatch.setattr(stdio, "Transcriber", engine)
    bad = [
        {"method": "transcribe", "audio": "x", "reduce_echo": "false"},
        {"method": "transcribe", "audio": "x", "quiet_vad": 0},
        {"method": "transcribe_project", "project": "x", "reduce_echo": True},
        {"method": "stream_open", "stream_id": 12, "reduce_echo": True},
        {"method": "process", "audio": "x", "output_dir": "d", "reduce_echo": False},
    ]
    assert all(not row["ok"] for row in _exchange(worker, *bad))
    engine.assert_not_called()
    assert not worker.streams
    engine.return_value.transcribe.return_value = ()
    request = {"method": "transcribe", "audio": "x"}
    rows = _exchange(worker, {**request, "reduce_echo": True}, request)
    assert all(row["ok"] for row in rows)
    calls = engine.return_value.transcribe.call_args_list
    assert [c.kwargs["reduce_echo"] for c in calls] == [True, False]


def test_onset_is_a_strict_per_stream_boolean_checked_before_loading_models(
    monkeypatch,
):
    model = Mock()
    monkeypatch.setattr(stdio, "Transcriber", model)
    worker = _worker()
    start = {"stream_id": "a", "method": "stream_open"}
    bad = [{**start, "recover_onset": value} for value in ("false", None, 1, 0)]
    bad.append({"method": "transcribe", "audio": "x", "recover_onset": True})
    assert all(not r["ok"] for r in _exchange(worker, *bad))
    model.assert_not_called()
    opened = [
        start,
        {**start, "stream_id": "b", "recover_onset": False},
        {**start, "stream_id": "c", "recover_onset": True},
    ]
    assert all(r["ok"] for r in _exchange(worker, *opened))
    calls = model.return_value.open_stream.call_args_list
    assert [c.kwargs["recover_onset"] for c in calls] == [True, False, True]


def test_vad_gain_rejected_before_loading_and_scoped_to_one_stream(monkeypatch):
    model = Mock()
    monkeypatch.setattr(stdio, "Transcriber", model)
    worker = _worker()
    start = {"stream_id": "a", "method": "stream_open"}
    bad = [{**start, "vad_gain": v} for v in (0, 3, 32, "4", 4.0, True, False, None)]
    bad.append({"method": "transcribe", "audio": "x", "vad_gain": 4})
    assert all(not r["ok"] for r in _exchange(worker, *bad))
    model.assert_not_called()
    opened = [
        {**start, "vad_gain": 4},
        {**start, "stream_id": "b"},
        {**start, "stream_id": "c", "vad_gain": 16},
    ]
    assert all(r["ok"] for r in _exchange(worker, *opened))
    assert [
        c.kwargs["vad_gain"] for c in model.return_value.open_stream.call_args_list
    ] == [4, 1, 16]
