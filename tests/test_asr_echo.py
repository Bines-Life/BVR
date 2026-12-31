"""只对显式要求去回声的离线识别窗口做处理。"""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from bvr.asr import Transcriber
from bvr.asr.echo import reduce_window_echo
from bvr.audio import AudioData
from bvr.cli import main
from bvr.timeline import TimelineClip
from bvr.vad import SpeechSegment

RATE = 16000


def _dry():
    rng = np.random.default_rng(319)
    x = rng.normal(0, 0.06, RATE * 4).astype("float32")
    return np.pad(x, (0, RATE // 2))


def _wet(x, *taps):
    y = x.copy()
    for lag, gain in taps:
        y[lag:] += gain * x[:-lag]
    return y


@pytest.mark.parametrize(
    "taps",
    [
        [(633, 0.44)],
        [(1872, -0.44)],
        [(7433, 0.62)],
        [(6089, 0.4), (2104, -0.2)],
    ],
)
def test_stable_echo_is_suppressed_without_moving_or_mutating_samples(taps):
    x = _dry()
    source = _wet(x, *taps)
    wet = np.repeat(source, 2)[::2]
    wet.setflags(write=False)
    dry = reduce_window_echo(wet, RATE)
    assert dry.shape == source.shape and dry.dtype == source.dtype
    assert np.linalg.norm(dry - x) < 0.15 * np.linalg.norm(wet - x)
    np.testing.assert_array_equal(wet, source)


@pytest.mark.parametrize(
    "kind",
    [
        "silence",
        "tone",
        "clear",
        "short",
        "quiet",
        "claps",
        "repeat",
        "changed",
        "unstable",
    ],
)
def test_insufficient_or_changing_echo_evidence_keeps_the_input(kind):
    x = _dry()
    if kind == "silence":
        x.fill(0)
    elif kind == "tone":
        x = np.sin(2 * np.pi * 230 * np.arange(len(x)) / RATE).astype("float32")
    elif kind == "short":
        x = _wet(x, (3200, 0.45))[: 2 * RATE - 1]
    elif kind == "quiet":
        x = _wet(x, (3152, 0.5)) * 1e-7
    elif kind == "claps":
        x.fill(0)
        x[400], x[4480] = 0.76, 0.38
    elif kind == "repeat":
        # 孤立发音重复一次，再完整复读三组。倒谱也有峰，不能吃掉第二声。
        syllable = x[:3072]
        x = np.tile(
            np.concatenate([syllable, syllable * 0.5, np.zeros(8000)]), 3
        ).astype("float32")
    elif kind == "changed":
        middle = len(x) // 2
        x = np.r_[_wet(x, (6400, 0.55))[:middle], _wet(x, (2102, 0.38))[middle:]]
    elif kind == "unstable":
        x = _wet(x, (4179, 0.97))
    assert reduce_window_echo(x, RATE) is x


def test_only_recognition_receives_filtered_windows(monkeypatch):
    engine = object.__new__(Transcriber)
    engine._vad = Mock()
    engine._decode = Mock(return_value=None)
    x = _dry()
    wet = _wet(x, (4656, 0.45))
    samples = np.r_[wet, np.zeros(RATE, np.float32), x]
    audio = AudioData(samples, RATE, RATE)
    samples.setflags(write=False)
    engine._vad.segments.return_value = [
        SpeechSegment(0, len(x) - 1600),
        SpeechSegment(len(x) + RATE + 1600, len(samples)),
    ]
    probe = Mock(wraps=reduce_window_echo)
    monkeypatch.setattr("bvr.asr.service.reduce_window_echo", probe)
    for enabled in (False, np.bool_(True), False):
        assert engine.transcribe(audio, reduce_echo=enabled, offset_ms=121) == ()
    assert probe.call_count == 2
    for call in engine._vad.segments.call_args_list:
        np.testing.assert_array_equal(call.args[0], samples)
    orig, clear, filtered, next_clear, again, _ = engine._decode.call_args_list
    assert orig.args[1:] == filtered.args[1:] == again.args[1:]
    assert orig.kwargs == filtered.kwargs == again.kwargs
    np.testing.assert_array_equal(orig.args[0], wet)
    np.testing.assert_array_equal(again.args[0], wet)
    np.testing.assert_array_equal(next_clear.args[0], clear.args[0])
    assert np.linalg.norm(filtered.args[0] - x) < 0.15 * np.linalg.norm(wet - x)


def test_reject_unsupported_combination_before_decoding():
    engine = object.__new__(Transcriber)
    for clips in ([], [TimelineClip(0, 20)]):
        with pytest.raises(ValueError, match="clips"):
            engine.transcribe(b"invalid", clips=clips, reduce_echo=True)
    for option in ("false", 1, None, np.array(False), Mock(spec=bool)):
        with pytest.raises(TypeError, match="reduce_echo"):
            engine.transcribe(b"invalid", reduce_echo=option)
    with pytest.raises(TypeError, match="reduce_echo"):
        engine.transcribe_project("ignored", reduce_echo=True)
    with pytest.raises(TypeError, match="reduce_echo"):
        engine.open_stream(reduce_echo=True)


@pytest.mark.parametrize("quiet", [False, True])
def test_cli_only_allows_echo_reduction_on_recordings(
    tmp_path, monkeypatch, capsys, quiet
):
    factory = Mock()
    monkeypatch.setattr("bvr.cli.transcribe.Transcriber", factory)
    manifest = tmp_path / "timeline.json"
    manifest.write_text("{}", encoding="utf-8")
    for p in (tmp_path, manifest):
        assert main(["transcribe", str(p), "--reduce-echo"]) == 1
        assert "--reduce-echo" in capsys.readouterr().err
    factory.assert_not_called()
    engine = factory.return_value
    engine.progress_tracker = None
    engine.transcribe.return_value = ()
    wav = tmp_path / "demo.wav"
    wav.touch()
    cmd = ["transcribe", str(wav), "--reduce-echo", "--offline", "--json"]
    assert main(cmd + (["--quiet-vad"] if quiet else [])) == 0
    assert json.loads(capsys.readouterr().out) == {"utterances": []}
    options = engine.transcribe.call_args.kwargs
    assert options["reduce_echo"] is True and options["quiet_vad"] is quiet


@pytest.mark.parametrize("lag", [480, 481, 7999, 8000])
def test_reflection_delay_boundaries_are_inclusive(lag):
    dry = _dry()
    wet = _wet(dry, (lag, 0.47))
    result = reduce_window_echo(wet, RATE)
    assert np.linalg.norm(result - dry) < 0.15 * np.linalg.norm(wet - dry)


@pytest.mark.parametrize("lag", [479, 8001])
def test_reflections_just_outside_the_interval_are_ignored(lag):
    wet = _wet(_dry(), (lag, 0.47))
    assert reduce_window_echo(wet, RATE) is wet


@pytest.mark.parametrize("width", [693, 1728, 3119, 3937, 6440])
def test_immediate_replay_of_every_packet_is_not_a_room_echo(width):
    raw = _dry()
    blocks = raw[: len(raw) // width * width].reshape(-1, width)
    audio = np.column_stack([blocks, 0.66 * blocks]).reshape(-1)
    assert reduce_window_echo(audio, RATE) is audio
