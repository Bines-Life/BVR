from __future__ import annotations

import json
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import Transcriber
from bvr.asr.service import _windows
from bvr.cli import main
from bvr.errors import BvrError, ModelChecksumError, ModelUnavailableError
from bvr.models import ensure_asr_models
from bvr.models.manifest import SENSE_VOICE_MODEL
from bvr.vad import SpeechSegment


@pytest.fixture
def backend(monkeypatch, tmp_path):
    """Exercise the public runner with deterministic model output and real audio I/O."""
    recognizer = Mock()
    recognizer.create_stream.return_value.result = SimpleNamespace(
        text=" 猫 ", lang="<|zh|>", tokens=["猫"], timestamps=[0.25]
    )
    vad = Mock()
    vad.segments.side_effect = lambda a: [SpeechSegment(0, len(a))]
    monkeypatch.setattr("bvr.asr.service.ensure_asr_models", lambda *a, **kw: tmp_path)
    monkeypatch.setattr("bvr.asr.service.SileroSegmenter", lambda *a: vad)
    monkeypatch.setattr(
        "bvr.asr.service.sherpa_onnx.OfflineRecognizer.from_sense_voice",
        lambda **kw: recognizer,
    )
    return recognizer


def test_sdk_pcm_and_absolute_token_times(backend):
    pcm = np.full((48000, 2), 8192, np.int16)
    captions = Transcriber().transcribe(
        (pcm, 48000), offset_ms=2000, track_id="mic", speaker_id="alice"
    )
    assert len(captions) == 1
    assert captions[0].to_dict() == {
        "track_id": "mic",
        "speaker_id": "alice",
        "text": "猫",
        "language": "zh",
        "start_ms": 2000,
        "end_ms": 3000,
        "tokens": [{"text": "猫", "time_ms": 2250}],
    }
    rate, audio = backend.create_stream.return_value.accept_waveform.call_args.args
    assert rate == 16000 and audio.shape == (16000,)
    assert audio[500] == pytest.approx(0.25, abs=0.001)
    assert Transcriber().transcribe((pcm, 48000), clips=[]) == ()


def test_decode_windows_cover_long_region_without_gaps():
    samples = np.ones(16000 * 63, np.float32)
    samples[27 * 16000 : 27 * 16000 + 320] = 0
    windows = list(_windows(samples, [(16000 * 2, 16000 * 63), (0, 16000 * 2)]))
    assert windows[0][0] == 0 and windows[-1][1] == len(samples)
    assert all(0 < end - start <= 30 * 16000 for start, end in windows)
    assert all(a[1] == b[0] for a, b in pairwise(windows))
    assert 27 * 16000 <= windows[0][1] < 27 * 16000 + 320


@pytest.mark.parametrize(("rate", "frames"), [(44100, 176464), (48000, 192070)])
def test_final_caption_and_token_stay_within_master_duration(
    backend, tmp_path, rate, frames
):
    # Rounding up to the next 16 kHz sample would extend this timeline to 4002 ms.
    duration_ms = round(frames / rate * 1000)
    audio = np.full(frames, 0.1, dtype=np.float32)
    backend.create_stream.return_value.result.timestamps = [frames / rate + 0.01]
    engine = Transcriber()
    (caption,) = engine.transcribe((audio, rate), offset_ms=750)
    assert caption.end_ms == caption.tokens[-1].time_ms == 750 + duration_ms

    sf.write(tmp_path / "speech.wav", audio, rate)
    track = {
        "kind": "speech",
        "track_id": "a",
        "file": "speech.wav",
        "clips": [{"start_ms": 0, "end_ms": duration_ms}],
    }
    manifest = {
        "schema_version": "bvr.timeline.v1",
        "duration_ms": duration_ms,
        "tracks": [track],
    }
    (tmp_path / "timeline.json").write_text(json.dumps(manifest), encoding="utf-8")
    project = engine.transcribe_project(tmp_path)
    (row,) = project["tracks"][0]["utterances"]
    assert (
        row["end_ms"] == row["tokens"][-1]["time_ms"] == project["duration_ms"] == 4001
    )


def test_project_cli_preserves_tracks_overlap_and_last_good_output(
    backend, tmp_path, capsys
):
    sf.write(tmp_path / "a.wav", np.full(32000, 0.2, np.float32), 16000)
    tracks = [
        {
            "track_id": "a",
            "file": "a.wav",
            "kind": "speech",
            "speaker_id": "alice",
            "clips": [
                {"start_ms": 500, "end_ms": 800},
                {"start_ms": 990, "end_ms": 1400},
            ],
        },
        {
            "track_id": "b",
            "file": "a.wav",
            "kind": "speech",
            "clips": [{"start_ms": 750, "end_ms": 1150}],
        },
        {"track_id": "music", "kind": "music_vocals", "file": "missing.wav"},
    ]
    project = {
        "schema_version": "bvr.timeline.v1",
        "tracks": tracks,
        "future_field": 123,
        "metadata": {"custom": True},
    }
    manifest = tmp_path / "timeline.json"
    manifest.write_text(json.dumps(project), encoding="utf-8")
    original = manifest.read_bytes()
    assert main(["transcribe", str(tmp_path), "--offline", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    sidecar = tmp_path / "timeline.asr.json"
    assert (
        result == json.loads(sidecar.read_text(encoding="utf-8"))
        and manifest.read_bytes() == original
    )
    assert result["future_field"] == 123 and result["metadata"]["custom"]
    a, b, music = result["tracks"]
    assert music == tracks[2] and a["clips"] == tracks[0]["clips"]
    u, v = a["utterances"][0], b["utterances"][0]
    assert len(a["utterances"]) == 1 and (u["start_ms"], u["end_ms"]) == (400, 1500)
    assert u["speaker_id"] == "alice" and v["speaker_id"] is None
    assert v["track_id"] == "b" and (v["start_ms"], v["end_ms"]) == (650, 1250)
    good = sidecar.read_bytes()
    assert Transcriber().transcribe_project(sidecar) == result
    assert sidecar.read_bytes() == good
    tracks[1]["file"] = "../outside.wav"
    manifest.write_text(json.dumps(project), encoding="utf-8")
    with pytest.raises(BvrError, match="工程目录之外"):
        Transcriber().transcribe_project(tmp_path)
    assert sidecar.read_bytes() == good


def test_offline_assets_distinguish_missing_from_corrupt(tmp_path):
    with pytest.raises(ModelUnavailableError, match="asr-only"):
        ensure_asr_models(tmp_path, download=False)
    model = tmp_path / SENSE_VOICE_MODEL.filename
    model.parent.mkdir()
    model.write_bytes(b"bad")
    with pytest.raises(ModelChecksumError, match="asr-only"):
        ensure_asr_models(tmp_path, download=False)


def test_stream_chunks_keep_partial_tail_and_flush_once(backend):
    transcriber = Transcriber()
    session = transcriber.open_stream(offset_ms=5000)
    vad = session._vad
    vad.empty.return_value = True
    pcm = np.full(1200, 8192, np.int16)
    assert session.accept(pcm[:111]) == ()
    assert session.accept(pcm[111:]) == ()
    assert vad.accept_waveform.call_count == 2
    for call in vad.accept_waveform.call_args_list:
        np.testing.assert_array_equal(call.args[0], np.full(512, 0.25))
    vad.empty.side_effect = [False, True]
    vad.front = SimpleNamespace(start=160, samples=[0.25] * (1536 - 160))
    (u,) = session.flush()
    assert (u.start_ms, u.end_ms) == (5010, 5075)
    assert session.flush() == () and vad.flush.call_count == 1
    with pytest.raises(ValueError, match="结束"):
        session.accept(pcm)
