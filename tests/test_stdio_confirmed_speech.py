"""宿主先划定整句的 JSON 行接口。只读取本条请求的 PCM。"""

import argparse
import base64
import json
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import TimelineClip
from bvr.asr import TimedToken, Utterance
from bvr.examples import stdio


def _request(n=400):
    pcm = np.resize(np.array([-32768, 0, 32767, -1], dtype="<i2"), n)
    return {
        "id": 7,
        "method": "transcribe_confirmed_speech",
        "confirmed_speech": True,
        "channels": 1,
        "sample_rate": 16000,
        "pcm": base64.b64encode(pcm.tobytes()).decode(),
    }


def _send(worker, request):
    line, done = stdio._reply(worker, json.dumps(request).encode())
    assert not done and line.count(b"\n") == 1
    result = json.loads(line)
    assert result["id"] == request["id"]
    return result


@pytest.fixture
def worker(monkeypatch):
    tr = Mock()
    tr.return_value.transcribe.return_value = ()
    monkeypatch.setattr(stdio, "Transcriber", tr)
    return stdio._Worker(argparse.Namespace(models_dir="local", language="auto"))


def test_only_explicit_endpoints_can_skip_vad(worker):
    q = _request()
    for k in ("confirmed_speech", "sample_rate", "channels", "pcm"):
        assert not _send(worker, {a: b for a, b in q.items() if a != k})["ok"]
    for key, wrong in {
        "confirmed_speech": (None, False, "true", 1, 1.0),
        "sample_rate": (None, 8000, True, "16000", 16000.0),
        "channels": (2, True, 1.0, "1"),
        "track_id": (None, 0, "", "\0", "\ud800"),
        "speaker_id": (True, 0, "", "\0", "\udfff"),
        "offset_ms": (-1, False, 1.0, 2**53 - 25),
        "pcm": (
            "!",
            None,
            1,
            "",
            _request(399)["pcm"],
            _request(32001)["pcm"],
            base64.b64encode(bytes(801)).decode(),
            q["pcm"] + "\n",
        ),
    }.items():
        for value in wrong:
            assert not _send(worker, {**q, key: value})["ok"]
    for extra in (
        "audio",
        "clips",
        "encoding",
        "quiet_vad",
        "reduce_echo",
        "vad_gain",
        "speaker_count",
        "stream_id",
        "confirmed_overlap",
        "output_dir",
        "write",
    ):
        assert not _send(worker, {**q, extra: False})["ok"]
    # 编码最后两个填充位非零时，宽松解码仍能得到相同字节。
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    raw = q["pcm"]
    assert raw.endswith("=") and raw[-2] != "="
    alternative = raw[:-2] + alphabet[alphabet.index(raw[-2]) + 1] + "="
    assert base64.b64decode(alternative) == base64.b64decode(raw)
    assert not _send(worker, {**q, "pcm": alternative})["ok"]
    stdio.Transcriber.assert_not_called()


@pytest.mark.parametrize("n", [400, 401, 408, 409, 8024, 16001, 31999, 32000])
def test_full_pcm_and_integer_endpoint_applied_once(worker, n):
    q = _request(n)
    span = (n + 15) // 16
    offset = 2**53 - 1 - span
    # 尾部即使只多一个采样，也为整段预留安全的时间戳上界。
    assert not _send(worker, {**q, "offset_ms": offset + 1})["ok"]
    stdio.Transcriber.assert_not_called()
    u = Utterance(
        "短句",
        "甲",
        offset,
        offset + round(n / 16),
        "好",
        "zh",
        (TimedToken("好", offset + 10),),
    )
    stdio.Transcriber.return_value.transcribe.return_value = (u,)
    result = _send(
        worker, {**q, "offset_ms": offset, "speaker_id": "甲", "track_id": "短句"}
    )
    assert result == {
        "id": 7,
        "ok": True,
        "result": {
            "candidate_only": True,
            "samples": n,
            "sample_rate": 16000,
            "offset_ms": offset,
            "speaker_id": "甲",
            "track_id": "短句",
            "utterances": [json.loads(json.dumps(u.to_dict()))],
        },
    }
    transcribe = worker.asr.transcribe
    transcribe.assert_called_once()
    (src,) = transcribe.call_args.args
    samples, rate = src
    assert samples.dtype == np.float32 and rate == 16000
    expected = np.frombuffer(base64.b64decode(q["pcm"]), dtype="<i2") / 32768
    np.testing.assert_array_equal(samples, expected)
    assert transcribe.call_args.kwargs == {
        "clips": [TimelineClip(0, span)],
        "offset_ms": offset,
        "speaker_id": "甲",
        "track_id": "短句",
    }


def test_empty_candidates_never_fall_back_or_open_another_model(worker):
    q = _request()
    for value in (-32768, 0, 32767):
        raw = base64.b64encode(np.full(400, value, "<i2").tobytes()).decode()
        out = _send(worker, {**q, "pcm": raw})
        assert out["ok"] and out["result"]["utterances"] == []
    stdio.Transcriber.assert_not_called()
    worker.asr.transcribe.side_effect = [ValueError("private audio"), (), ()]
    assert _send(worker, q) == {"id": 7, "ok": False, "error": "ValueError"}
    for _ in range(2):
        result = _send(worker, q)["result"]
        assert result["track_id"] == "speech" and result["offset_ms"] == 0
        assert result["speaker_id"] is None and result["utterances"] == []
    assert worker.asr.transcribe.call_count == 3
    stdio.Transcriber.assert_called_once()
    worker.asr.open_stream.assert_not_called()
    assert "pipeline" not in vars(worker) and "pair_separator" not in vars(worker)


def test_pending_stream_is_untouched(worker):
    session = Mock()
    worker.streams[0] = session
    assert not _send(worker, _request())["ok"]
    assert worker.streams == {0: session} and not session.mock_calls
    stdio.Transcriber.assert_not_called()
    assert _send(worker, {"id": 8, "method": "stream_cancel", "stream_id": 0})["ok"]
    assert _send(worker, _request())["ok"]
    worker.asr.transcribe.assert_called_once()
