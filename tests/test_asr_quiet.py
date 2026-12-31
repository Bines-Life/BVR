"""离线弱语音只提升 Silero 的检测输入，所有字幕和时间戳仍从原采样解码。"""

import json
from threading import RLock
from unittest.mock import Mock

import numpy as np
import pytest

from bvr.asr import Transcriber
from bvr.asr.service import _quiet_vad_levels
from bvr.audio import AudioData
from bvr.cli import main
from bvr.config import EngineConfig
from bvr.timeline import TimelineClip
from bvr.vad import SileroSegmenter, SpeechSegment


def test_vad_adjustment_is_frame_local_and_resets_after_call():
    segmenter = object.__new__(SileroSegmenter)
    segmenter.config = EngineConfig()
    segmenter._lock = RLock()
    segmenter._vad = Mock()
    segmenter._vad.empty.return_value = True
    pcm = np.linspace(0.09, 0.11, (512 * 5 + 37) * 2, dtype=np.float32)[::2]
    original = pcm.copy()
    pcm.setflags(write=False)
    for options in ({"input_gain": 10.0, "input_mean": 0.1}, {}):
        segmenter._vad.accept_waveform.reset_mock()
        assert segmenter.segments(pcm, **options) == []
        calls = segmenter._vad.accept_waveform.call_args_list
        assert len(calls) == 6
        wanted = (pcm - np.float32(0.1)) * 10 if options else pcm
        # 填充部分始终为零，不能在最后 475 个点上引入负直流。
        received = np.concatenate([c.args[0] for c in calls])
        np.testing.assert_array_equal(received, np.pad(wanted, (0, 475)))
        np.testing.assert_array_equal(pcm, original)


@pytest.mark.parametrize(
    "mean,gain",
    [(np.nan, 1), (0, np.inf), (0, 0), (0, -1), (1e40, 1), (0, 1e40), (1e20, 1e20)],
)
def test_invalid_adjustments_do_not_reach_vad(mean, gain):
    segmenter = object.__new__(SileroSegmenter)
    segmenter.config = EngineConfig()
    segmenter._lock = RLock()
    segmenter._vad = Mock()
    with pytest.raises(ValueError, match="增益"):
        segmenter.segments(np.zeros(512, np.float32), input_mean=mean, input_gain=gain)
    segmenter._vad.accept_waveform.assert_not_called()


def _varying_pitch():
    frames = [np.sin(np.arange(2400) * (2 * np.pi / p)) for p in (120, 80)]
    return np.tile(np.concatenate(frames), 3).astype(np.float32)


@pytest.mark.parametrize("peak", [0.0003, 0.005, 0.04, 0.10])
@pytest.mark.parametrize("bias", [0.0, 0.3, -0.3])
def test_quiet_asr_only_adjusts_the_vad(peak, bias):
    pcm = _varying_pitch() * peak + bias
    pcm.setflags(write=False)
    engine = object.__new__(Transcriber)
    engine._vad = Mock()
    engine._vad.segments.return_value = [SpeechSegment(0, len(pcm))]
    engine._decode = Mock(return_value=None)
    audio = AudioData(pcm, 16000, 16000)
    assert engine.transcribe(audio, quiet_vad=True) == ()
    assert engine._vad.segments.call_args.args[0] is pcm
    params = engine._vad.segments.call_args.kwargs
    assert params["input_mean"] == pytest.approx(bias, abs=1e-7)
    assert 1 < params["input_gain"] <= 10 ** (30 / 20)
    assert peak * params["input_gain"] <= 10 ** (-18 / 20) + 1e-6
    np.testing.assert_array_equal(engine._decode.call_args.args[0], pcm)
    engine._vad.reset_mock()
    engine.transcribe(audio, clips=[TimelineClip(0, 1000)])
    engine.transcribe(audio, clips=[])
    engine._vad.segments.assert_not_called()


def test_controls_pass_original_samples_without_adjustment():
    engine = object.__new__(Transcriber)
    engine._vad = Mock()
    engine._vad.segments.return_value = []
    rng = np.random.default_rng(892)
    speech = _varying_pitch() * 0.25
    for pcm in (
        np.zeros(16000, np.float32),
        np.full(16000, -0.05, np.float32),
        np.pad(speech, (45 * 16000, 45 * 16000)),
        np.concatenate([speech * 0.02, [0.9]]).astype(np.float32),
        rng.integers(-1, 2, 16000).astype(np.float32) / 32768,
        rng.integers(-2, 3, 16000).astype(np.float32) / 128,
        np.tile(np.array([0.01] + [0.0] * 999, dtype=np.float32), 16),
        np.linspace(-0.01, 0.01, 16000, dtype=np.float32),
        np.pad(_varying_pitch()[:300], (0, 15700)) * 0.005,
        np.sin(np.arange(16000) * (2 * np.pi / 80)).astype(np.float32) * 0.005,
        rng.normal(0, 0.0005, 16000).astype(np.float32),
    ):
        audio = AudioData(pcm, 16000, 16000)
        assert engine.transcribe(audio, quiet_vad=True) == ()
        assert engine._vad.segments.call_args.args[0] is pcm
        assert engine._vad.segments.call_args.kwargs == {}


def test_low_end_gain_is_continuous_and_bounded():
    signal = _varying_pitch()
    gains = [
        (_quiet_vad_levels(signal * (units / 32768)) or (0, 1))[1]
        for units in (3.99, 4, 4.01, 5, 6, 7, 8, 9)
    ]
    assert 1 == gains[0] == gains[1] < gains[2] < 1.1
    assert gains == sorted(gains)
    assert gains[-1] == gains[-2] == pytest.approx(10 ** (30 / 20))


def test_quiet_vad_is_opt_in_per_recording(monkeypatch):
    engine = object.__new__(Transcriber)
    engine._vad = Mock()
    engine._vad.segments.return_value = []
    signal = _varying_pitch() * 0.005
    audio = AudioData(signal, 16000, 16000)
    inspect = Mock(wraps=_quiet_vad_levels)
    monkeypatch.setattr("bvr.asr.service._quiet_vad_levels", inspect)
    engine.transcribe(audio)
    engine.transcribe(audio, quiet_vad=True)
    engine.transcribe(audio)
    assert inspect.call_count == 1
    first, enabled, last = engine._vad.segments.call_args_list
    assert first.kwargs == last.kwargs == {}
    assert enabled.kwargs["input_gain"] > 1
    for clips in ([], [TimelineClip(10, 100)]):
        with pytest.raises(ValueError, match="clips"):
            engine.transcribe(audio, clips=clips, quiet_vad=True)
    with pytest.raises(TypeError, match="quiet_vad"):
        engine.transcribe(audio, quiet_vad="false")
    with pytest.raises(TypeError, match="quiet_vad"):
        engine.open_stream(quiet_vad=True)
    with pytest.raises(TypeError, match="quiet_vad"):
        engine.transcribe_project("project", quiet_vad=True)


@pytest.mark.parametrize("progress", [False, True])
def test_quiet_vad_cli_is_only_for_single_audio(
    tmp_path, monkeypatch, capsys, progress
):
    factory = Mock()
    engine = factory.return_value
    engine.progress_tracker = Mock() if progress else None
    engine.transcribe.return_value = ()
    monkeypatch.setattr("bvr.cli.transcribe.Transcriber", factory)
    manifest = tmp_path / "timeline.JSON"
    manifest.write_text("{}", encoding="utf-8")
    for source in (tmp_path, manifest):
        assert main(["transcribe", str(source), "--quiet-vad"]) == 1
        assert "--quiet-vad" in capsys.readouterr().err
    factory.assert_not_called()
    path = tmp_path / "speech.wav"
    path.touch()
    args = ["transcribe", str(path), "--quiet-vad", "--json", "--offline"]
    assert main(args + (["--progress"] if progress else [])) == 0
    assert json.loads(capsys.readouterr().out) == {"utterances": []}
    assert engine.transcribe.call_args.args == (path,)
    options = engine.transcribe.call_args.kwargs
    assert options["quiet_vad"] is True
    assert callable(options.get("progress")) is progress
