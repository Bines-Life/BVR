"""检查最终背景中的残留语音，保持旧分析与写出波形分离。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer.background_rendering import _has_background_speech
from bvr.errors import AudioLoadError, ModelError
from bvr.soundscape import SoundscapeAnalyzer, SoundscapeFrame

RATE = 16_000


@pytest.fixture
def engine():
    e = object.__new__(Decomposer)
    e.config = DecompositionConfig(auto_download=False)
    e._semantic = SimpleNamespace(probabilities=Mock(return_value={"Speech": 0.9}))
    e._progress_tracker = None
    return e


@pytest.mark.parametrize(
    "speech,other,level,end,minimum,warn",
    [
        (0.65, 0.54, -54.99, 1.50, 1.50, True),
        (0.65, 0.55, -54.99, 1.50, 1.50, False),
        (0.649, 0.20, -54.99, 1.50, 1.50, False),
        (0.90, 0.20, -55.01, 1.50, 1.50, False),
        (0.90, 0.20, -54.99, 1.49, 1.00, False),
        (0.90, 0.20, -54.99, 1.50, 1.51, False),
        (float("nan"), 0.20, -54.99, 1.50, 1.50, False),
    ],
)
def test_warning_uses_original_level_and_elapsed_time(
    speech, other, level, end, minimum, warn
):
    frames = [
        SoundscapeFrame(a, b, "unknown", other, speech) for a, b in [(0, 1), (1, end)]
    ]
    for gain in (0.125, 1, 64):
        audio = np.full(2 * RATE, gain * 10 ** (level / 20), dtype="f")
        assert _has_background_speech(iter(frames), audio, RATE, gain, minimum) is warn


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 44101, 48000])
def test_export_keeps_waveform_and_stops_after_enough_evidence(engine, rate):
    t = np.arange(rate * 10) / rate
    source = (0.003 * np.sin(2 * np.pi * 271 * t) + 0.001).astype("f")
    original = source.copy()
    source.flags.writeable = False
    assert engine._export_has_speech(source, rate, 16, 0.001)
    np.testing.assert_array_equal(source, original)
    assert engine._semantic.probabilities.call_count == 2
    for call in engine._semantic.probabilities.call_args_list:
        data, sr = call.args
        assert sr == RATE and data.shape == (2 * RATE,)
        assert abs(data.mean()) < 1e-5
        assert np.std(data) == pytest.approx(0.048 / np.sqrt(2), rel=0.005)


def test_missing_model_short_or_quiet_background_does_not_run_inference(engine):
    for size, value in ((2 * RATE, 0.25), (2 * RATE, 0.251), (23999, 0.45)):
        assert not engine._export_has_speech(np.full(size, value, "f"), RATE, 2, 0.25)
    engine._semantic.probabilities.assert_not_called()
    engine._semantic = None
    assert not engine._export_has_speech(np.ones(2 * RATE, "f"), RATE, 2, 0)


def test_incomplete_or_failed_extra_inference_has_no_evidence(engine, monkeypatch):
    audio = np.full(4 * RATE, 0.08, "f")
    for failure in (RuntimeError, OSError, ValueError, ModelError):
        engine._semantic.probabilities.side_effect = [{"Speech": 1}, failure("error")]
        assert not engine._export_has_speech(audio, RATE, 1, 0)
    engine._semantic.probabilities.side_effect = None
    engine._semantic.probabilities.return_value = {}
    assert not engine._export_has_speech(audio, RATE, 1, 0)
    monkeypatch.setattr(
        "bvr.decomposer.background_rendering._resample",
        Mock(side_effect=AudioLoadError("resampling")),
    )
    assert not engine._export_has_speech(audio, RATE, 1, 0)


def test_callback_error_is_not_a_model_failure(engine):
    message = OSError("host")
    engine._progress_update = Mock(side_effect=[None, message])
    with pytest.raises(OSError) as exc:
        engine._export_has_speech(np.ones(3 * RATE, "f"), RATE, 1, 0)
    assert exc.value is message
    assert engine._semantic.probabilities.call_count == 1


def test_complete_frame_api_preserves_callbacks_and_last_partial_hop(engine):
    progress = []
    analyzer = SoundscapeAnalyzer(
        engine._semantic,
        window_seconds=2,
        hop_seconds=1,
        progress=lambda i, n: progress.append((i, n)),
    )
    x = np.arange(3 * RATE + 1, dtype="f") / RATE
    frames = analyzer.frames(x)
    assert isinstance(frames, list)
    assert len(frames) == 4 and frames[-1].end == len(x) / RATE
    assert progress == [(i, 4) for i in range(1, 5)]
    assert analyzer.frames(np.array([], dtype="f")) == []
    with pytest.raises(ValueError):
        analyzer.frames(np.ones((3, 4), dtype="f"))


def test_short_export_subtracts_original_dc_before_padding(engine):
    # 小于模型 2 秒分析窗。补零只作上下文，不应被移位或计入证据。
    t = np.arange(24_000) / RATE
    signal = (0.2 + 0.004 * np.sin(2 * np.pi * 333 * t)).astype("f")
    before = signal.copy()
    assert engine._export_has_speech(signal, RATE, 8, 0.2)
    calls = engine._semantic.probabilities.call_args_list
    assert len(calls) == 2
    for call in calls:
        window, sr = call.args
        assert sr == RATE and len(window) == 2 * RATE
        np.testing.assert_array_equal(window[: len(signal)], (signal - 0.2) * 8)
        np.testing.assert_array_equal(window[len(signal) :], 0)
    np.testing.assert_array_equal(signal, before)


def test_unconfirmed_background_checks_each_hop_once(engine):
    data = np.full(85 * RATE + 1, 0.04, "f")
    engine._semantic.probabilities.return_value = {"Speech": 0.86, "Music": 0.80}
    assert not engine._export_has_speech(data, RATE, 1, 0)
    assert engine._semantic.probabilities.call_count == 86


@pytest.mark.parametrize(
    "hop, start, count, stride",
    [(4800, 6, 5, 1), (1600, 8, 15, 1), (4800, 5, 5, 2), (240, 11, 100, 3)],
)
@pytest.mark.parametrize(
    "delta,minimum,warn", [(0, 1.5, True), (-1, 1.5, False), (0, 1.500001, False)]
)
def test_threshold_counts_actual_samples_across_noncontiguous_hops(
    engine, hop, start, count, stride, delta, minimum, warn
):
    # 多段累计正好 24000 点。浮点秒累加曾随起点不同漏掉 1.5 秒。
    recorded = range(start, start + count * stride, stride)
    end = recorded[-1] + 1
    audio = np.full(hop * end + delta, 0.04, dtype="f")
    frames = [
        SoundscapeFrame(i * hop / RATE, (i + 1) * hop / RATE, "unknown", 0, 0.91)
        for i in recorded
    ]
    assert _has_background_speech(frames, audio, RATE, 1, minimum) is warn
    engine.config = DecompositionConfig(
        auto_download=False,
        event_hop_seconds=hop / RATE,
        min_speaker_track_seconds=minimum,
    )
    engine._semantic.probabilities.side_effect = [
        {"Speech": 0.91 if i in recorded else 0.0} for i in range(end)
    ]
    assert engine._export_has_speech(audio, RATE, 1, 0) is warn
    assert engine._semantic.probabilities.call_count == end


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {None: 0.8},
        {"Speech": None},
        {"Speech": np.array([0.8, 0.5])},
        {"Speech": 10**888},
        {"Speech": 1.0, "Music": np.nan},
        {"Speech": True},
        {"Speech": "0.87"},
        {"Speech": 0.9, "Music": -0.01},
    ],
)
def test_invalid_extra_tagger_response_is_not_evidence(engine, bad):
    engine._semantic.probabilities.side_effect = [{"Speech": 0.9}, bad]
    audio = np.full(2 * RATE, 0.04, dtype="f")
    assert not engine._export_has_speech(audio, RATE, 1, 0)
