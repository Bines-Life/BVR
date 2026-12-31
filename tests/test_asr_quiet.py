"""离线弱语音只提升 Silero 的检测输入，所有字幕和时间戳仍从原采样解码。"""

from threading import RLock
from unittest.mock import Mock

import numpy as np
import pytest

from bvr.asr import Transcriber
from bvr.asr.service import _quiet_vad_levels
from bvr.audio import AudioData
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


@pytest.mark.parametrize("mean,gain", [(np.nan, 1), (0, np.inf), (0, 0), (0, -1)])
def test_invalid_adjustments_do_not_reach_vad(mean, gain):
    segmenter = object.__new__(SileroSegmenter)
    segmenter.config = EngineConfig()
    with pytest.raises(ValueError, match="增益"):
        segmenter.segments(np.zeros(512, np.float32), input_mean=mean, input_gain=gain)


@pytest.mark.parametrize("peak", [0.0003, 0.005, 0.04, 0.10])
@pytest.mark.parametrize("bias", [0.0, 0.3, -0.3])
def test_quiet_asr_only_adjusts_the_vad(peak, bias):
    pcm = np.linspace(-peak, peak, 17017, dtype=np.float32) + bias
    pcm.setflags(write=False)
    engine = object.__new__(Transcriber)
    engine._vad = Mock()
    engine._vad.segments.return_value = [SpeechSegment(0, len(pcm))]
    engine._decode = Mock(return_value=None)
    audio = AudioData(pcm, 16000, 16000)
    assert engine.transcribe(audio) == ()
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
    speech = np.linspace(-0.25, 0.25, 16000, dtype=np.float32)
    for pcm in (
        np.zeros(16000, np.float32),
        np.full(16000, -0.05, np.float32),
        np.pad(speech, (45 * 16000, 45 * 16000)),
        np.concatenate([speech * 0.02, [0.9]]).astype(np.float32),
        rng.integers(-1, 2, 16000).astype(np.float32) / 32768,
        rng.integers(-2, 3, 16000).astype(np.float32) / 128,
        np.tile(np.array([0.01] + [0.0] * 999, dtype=np.float32), 16),
    ):
        audio = AudioData(pcm, 16000, 16000)
        assert engine.transcribe(audio) == ()
        assert engine._vad.segments.call_args.args[0] is pcm
        assert engine._vad.segments.call_args.kwargs == {}


def test_low_end_gain_is_continuous_and_bounded():
    signal = np.linspace(-1, 1, 4096, dtype=np.float32)
    gains = [
        (_quiet_vad_levels(signal * (units / 32768)) or (0, 1))[1]
        for units in (3.99, 4, 4.01, 5, 6, 7, 8, 9)
    ]
    assert 1 == gains[0] == gains[1] < gains[2] < 1.1
    assert gains == sorted(gains)
    assert gains[-1] == gains[-2] == pytest.approx(10 ** (30 / 20))
