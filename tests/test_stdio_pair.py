"""已确认双人重叠录音的本地 JSON 行交付。"""

import argparse
import base64
import json
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import PairSeparationError, separation
from bvr.asr import TimedToken, Utterance
from bvr.examples import stdio

_MODEL = "weights/双人.onnx"
_PCM = b"\x00\x80\xff\x7f\x01\x00\xff\xff" * 1280
_REQUEST = {
    "id": "pair",
    "method": "transcribe_confirmed_pair",
    "confirmed_overlap": True,
    "channels": 1,
    "sample_rate": 16000,
    "pcm": base64.b64encode(_PCM).decode(),
}


def _worker(path=_MODEL):
    return stdio._Worker(
        argparse.Namespace(pair_model=path, language="auto", models_dir="local")
    )


def _send(worker, request):
    encoded, done = stdio._reply(worker, json.dumps(request).encode())
    assert not done and encoded.count(b"\n") == 1
    return json.loads(encoded)


@pytest.fixture
def engines(monkeypatch):
    pair, asr = Mock(), Mock()
    monkeypatch.setattr(separation, "MossFormer2Separator", pair)
    monkeypatch.setattr(stdio, "Transcriber", asr)
    monkeypatch.setattr(stdio, "BVRPipeline", Mock(side_effect=AssertionError))
    pair.return_value.separate.side_effect = lambda x, *, sample_rate: (
        x * 0.25,
        x * 0.75,
    )
    asr.return_value.transcribe.return_value = ()
    return pair, asr


def test_explicit_pair_authorization_precedes_inference(engines, monkeypatch):
    pair, asr = engines
    worker = _worker()
    assert not _send(_worker(None), _REQUEST)["ok"]
    for k in ("confirmed_overlap", "sample_rate", "channels", "pcm"):
        assert not _send(worker, {n: v for n, v in _REQUEST.items() if n != k})["ok"]
    bad = {
        "confirmed_overlap": [1, False, "true", None],
        "sample_rate": [8000, 16000.0, "16000", True],
        "channels": [True, 1.0, "1", 2, 0],
        "offset_ms": [None, -1, False, 0.5, 2**53 - 320],
        "pcm": [
            "",
            None,
            7,
            "!",
            _REQUEST["pcm"] + "\n",
            base64.b64encode(_PCM[:-1]).decode(),
            base64.b64encode(_PCM[:-2]).decode(),
            base64.b64encode(bytes(len(_PCM))).decode(),
        ],
    }
    for field, values in bad.items():
        for value in values:
            assert not _send(worker, {**_REQUEST, field: value})["ok"]
    for extra in (
        "audio",
        "encoding",
        "stream_id",
        "speaker_id",
        "track_id",
        "output_dir",
        "pair_model",
        "write",
        "recover_onset",
        "clips",
    ):
        assert not _send(worker, {**_REQUEST, extra: _MODEL})["ok"]
    # 60 秒以上在创建解码缓冲前拒绝。
    decode = Mock(side_effect=AssertionError)
    monkeypatch.setattr(stdio, "_base64", decode)
    assert not _send(worker, {**_REQUEST, "pcm": "A" * 2560004})["ok"]
    decode.assert_not_called()
    pair.assert_not_called()
    asr.assert_not_called()


def test_pair_rejects_noncanonical_padding_and_fractional_end_overflow(engines):
    pair, asr = engines
    worker = _worker()
    padded = _REQUEST["pcm"]
    assert padded.endswith("w==")
    malformed = padded[:-3] + "x=="
    assert base64.b64decode(malformed, validate=True) == _PCM
    assert not _send(worker, {**_REQUEST, "pcm": malformed})["ok"]
    more = base64.b64encode(_PCM + bytes(2)).decode()
    assert not _send(worker, {**_REQUEST, "pcm": more, "offset_ms": 2**53 - 321})["ok"]
    pair.assert_not_called()
    asr.assert_not_called()


def test_pair_model_is_local_and_rechecked_after_load_failure(tmp_path, monkeypatch):
    path = tmp_path / "双人.onnx"
    worker = _worker(str(path))
    asr = Mock(side_effect=AssertionError)
    monkeypatch.setattr(stdio, "Transcriber", asr)
    for error in ("ModelUnavailableError", "ModelError"):
        assert _send(worker, _REQUEST) == {"id": "pair", "ok": False, "error": error}
        path.write_bytes(b"not-a-model")
    asr.assert_not_called()


def test_live_stream_never_waits_for_pair_inference(engines):
    pair, asr = engines
    worker = _worker()
    stream = asr.return_value.open_stream.return_value
    stream.flush.return_value = ()
    for key in [0, "0"]:
        assert _send(worker, {"method": "stream_open", "stream_id": key})["ok"]
    for key in ["0", 0]:
        assert not _send(worker, _REQUEST)["ok"]
        assert worker.streams[key] is stream
        assert _send(worker, {"method": "stream_cancel", "stream_id": key})["ok"]
    pair.assert_not_called()
    assert _send(worker, _REQUEST)["ok"]
    pair.assert_called_once_with(_MODEL)


def test_anonymous_channels_clock_pcm_and_reuse(engines):
    pair, asr = engines
    worker = _worker()
    offset = 2**53 - 321
    row = Utterance(
        "pair-1",
        None,
        offset,
        offset + 320,
        "好",
        "zh",
        (TimedToken("好", offset + 99),),
    )
    asr.return_value.transcribe.side_effect = [(row,), (), (), ()]
    result = _send(worker, {**_REQUEST, "offset_ms": offset})
    assert result == {
        "id": "pair",
        "ok": True,
        "result": {
            "candidate_only": True,
            "sample_rate": 16000,
            "samples": 5120,
            "offset_ms": offset,
            "tracks": [
                {
                    "track_id": "pair-1",
                    "speaker_id": None,
                    "utterances": [row.to_dict()],
                },
                {"track_id": "pair-2", "speaker_id": None, "utterances": []},
            ],
        },
    }
    separate = pair.return_value.separate
    x = separate.call_args.args[0]
    assert x.shape == (5120,) and x.dtype == np.float32
    assert separate.call_args.kwargs == {"sample_rate": 16000}
    np.testing.assert_array_equal(x[:4], [-1, 32767 / 32768, 1 / 32768, -1 / 32768])
    for i, record in enumerate(asr.return_value.transcribe.call_args_list, 1):
        wave, rate = record.args[0]
        assert rate == 16000 and wave.dtype == np.float32
        np.testing.assert_array_equal(wave, x * (0.25 if i == 1 else 0.75))
        assert record.kwargs == {
            "track_id": f"pair-{i}",
            "speaker_id": None,
            "offset_ms": offset,
        }
    # 即使下一次没有识别到字，也保留两个本次请求的匿名槽。
    second = _send(
        worker,
        {**_REQUEST, "pcm": base64.b64encode(_PCM * 187 + b"\0" * 5120).decode()},
    )
    assert second["result"]["samples"] == 960000 and second["result"]["offset_ms"] == 0
    assert [q["utterances"] for q in second["result"]["tracks"]] == [[], []]
    assert separate.call_count == 2
    pair.assert_called_once_with(_MODEL)
    asr.assert_called_once_with(
        models_dir="local", language="auto", auto_download=False
    )


def test_atomic_failures_and_retry_without_leaking_first_track(engines):
    pair, asr = engines
    worker = _worker()
    engine = pair.return_value
    pair.side_effect = [OSError(_MODEL), engine]
    engine.separate.side_effect = [
        PairSeparationError("私密音频"),
        (np.zeros(5120), np.ones(5120)),
        (np.ones(5120), np.zeros(5120)),
    ]
    row = Utterance("pair-1", None, 0, 140, "不应回传", "zh", ())
    asr.return_value.transcribe.side_effect = [(row,), RuntimeError(_MODEL), (), ()]
    for error in ("OSError", "PairSeparationError", "RuntimeError"):
        assert _send(worker, _REQUEST) == {"id": "pair", "ok": False, "error": error}
    assert _send(worker, _REQUEST)["ok"]
    assert pair.call_count == 2 and asr.return_value.transcribe.call_count == 4
