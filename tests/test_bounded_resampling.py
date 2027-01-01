"""大互质比的采样时钟、内存边界和各个模型入口。"""

from __future__ import annotations

import os
from math import ceil, gcd, lcm
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from bvr import _resampling as rs
from bvr.adaptive_diarization.process import _AdaptiveProcessMixin
from bvr.asr.clip_audio import clip_windows, sparse_windows
from bvr.audio import _resample, load_audio_pair
from bvr.decomposer.audio_ops import _resample_to_master
from bvr.errors import ModelError
from bvr.evaluation.audio import load_room_response
from bvr.separation.diarizer import SherpaDiarizer
from bvr.separation.spleeter import SpleeterSeparator


@pytest.mark.parametrize(
    "rate", [8000, 11025, 16000, 22050, 44100, 48000, 96000, 192000, 384000, 768000]
)
def test_ordinary_rates_keep_polyphase_for_analysis_and_master(rate, monkeypatch):
    monkeypatch.setattr(
        rs, "_convert", lambda *_a, **_kw: pytest.fail("unexpected PyAV")
    )
    x = np.random.default_rng(81).normal(0, 0.4, (1003, 2)).astype("f4")[::-1]
    for source, target in ((16000, rate), (rate, 16000)):
        divisor = gcd(source, target)
        expected = resample_poly(x, target // divisor, source // divisor)
        np.testing.assert_array_equal(_resample(x, source, target), expected)


@pytest.mark.parametrize("factor", [16383, 16384, 16385])
def test_threshold_applies_to_reduced_ratio(factor, monkeypatch):
    seen = Mock(wraps=resample_poly)
    monkeypatch.setattr(rs, "resample_poly", seen)
    x = np.random.default_rng(83).normal(size=1633).astype("f4")
    y = rs.resample(x, 3 * factor, 3 * 15997)
    assert bool(seen.call_count) == (factor <= 16384)
    expected = resample_poly(x, 15997, factor)
    assert np.linalg.norm(y - expected) < 0.02 * np.linalg.norm(expected)


@pytest.mark.parametrize(
    "source,target",
    [
        (1000, 767999),
        (767999, 1000),
        (16000, 767999),
        (767999, 16000),
        (48001, 16000),
        (16000, 44101),
    ],
)
def test_short_impulses_and_phase_aligned_blocks(source, target, monkeypatch):
    monkeypatch.setattr(rs, "resample_poly", lambda *_: pytest.fail("large FIR"))
    for n in (1, 2, source // 16, source // 16 + 1, source // 8):
        length = ceil(n * target / source)
        for i in {0, min(1, n - 1), n // 2, n - 1}:
            x = np.zeros(n, dtype="f4")
            x[i] = 1
            y = _resample(x, source, target)
            assert len(y) == length and y.dtype == np.float32
            assert np.isfinite(y).all() and np.max(y) > 0
            ideal = min(length - 1, i * target / source)
            assert abs(int(abs(y).argmax()) - ideal) <= 0.501


def test_extreme_upsampling_limits_work_blocks(monkeypatch):
    seen = []
    original = rs._blocks

    def record(samples, block, lead, tail):
        for chunk in original(samples, block, lead, tail):
            seen.append(len(chunk))
            yield chunk

    monkeypatch.setattr(rs, "_blocks", record)
    rs.resample(np.ones(2, "f4"), 1000, 767999)
    assert not seen
    rs.resample(np.ones(1002, "f4"), 1000, 767999)
    assert max(seen) * 767999 // 1000 <= 131072


@pytest.mark.parametrize("rate", [44101, 192001, 767999])
def test_passband_clock_and_alias_rejection(rate):
    t = np.arange(rate // 2) / rate
    band = np.sin(2 * np.pi * t * 1400)
    above_nyquist = np.cos(2 * np.pi * t * 14700)
    x = np.stack([band, above_nyquist], axis=1).astype(">f4")[::-1].copy()[::-1]
    x.setflags(write=False)
    y = _resample(x, rate, 16000)
    target = np.sin(2 * np.pi * np.arange(len(y)) * 1400 / 16000)
    np.testing.assert_allclose(y[20:-20, 0], target[20:-20], atol=0.004)
    assert np.max(np.abs(y[20:-20, 1])) < 0.003
    assert y.flags.c_contiguous and y.shape == (8000, 2)


@pytest.mark.parametrize("rate", [44101, 192001])
def test_sparse_clip_windows_and_polarity_use_the_full_clock(rate, tmp_path):
    x = np.random.default_rng(8).normal(0, 0.15, rate * 6 + 101).astype("f4")
    pcm = np.stack([x, -x], axis=1)
    pcm.setflags(write=False)
    path = tmp_path / "dual.wav"
    sf.write(path, pcm, rate, subtype="FLOAT")
    regions = [(0, 1), (24512, 25792), (30592, 30712), (35528, 35544), (95999, 96160)]
    cropped = sparse_windows(path, regions, isolate=True)
    assert cropped is not None
    full = clip_windows((pcm, rate), regions)
    assert cropped[1] == full[1]
    for (a, left), (b, right) in zip(cropped[0], full[0], strict=True):
        assert a == b
        np.testing.assert_array_equal(left, right)
    master, analysis = load_audio_pair((pcm, rate))
    assert master.inverted_stereo
    np.testing.assert_array_equal(master.samples, pcm)
    np.testing.assert_array_equal(analysis.samples, _resample(x, rate, 16000))
    aligned = _resample_to_master(analysis.samples, 16000, master)
    assert len(aligned) == len(x)
    np.testing.assert_array_equal(
        aligned, _resample(analysis.samples, 16000, rate)[: len(x)]
    )


def test_room_response_keeps_double_precision_until_normalized(tmp_path):
    x = np.random.default_rng(7).normal(0, 0.15, 48001).astype("f4")
    path = tmp_path / "room.wav"
    sf.write(path, np.stack([x, -x], axis=1), 48001, subtype="FLOAT")
    y = x.astype(np.float64)
    ref = rs.resample(y - y.mean(), 48001, 16000)
    assert ref.dtype == np.float64
    expected = (ref / np.sqrt(np.mean(ref**2))).astype("f4")
    np.testing.assert_array_equal(load_room_response(path), expected)
    np.testing.assert_array_equal(load_room_response(path, channel=1), -expected)


def test_diarizer_backends_keep_the_same_sampling_grid():
    x = np.random.default_rng(81).normal(size=192002).astype("f4")
    y = _resample(x, 192001, 16000)
    adapter = object.__new__(SherpaDiarizer)
    adapter.sample_rate = 16000
    adapter._adaptive = Mock()
    adapter.process(x, 192001)
    samples, rate = adapter._adaptive.process.call_args.args
    assert rate == 16000
    np.testing.assert_array_equal(samples, y)
    backend = object.__new__(_AdaptiveProcessMixin)
    backend.sample_rate = 16000
    backend._lock = RLock()
    backend._run_segmentation = Mock(return_value=np.empty(0))
    assert backend.process(x, 192001).num_speakers == 0
    np.testing.assert_array_equal(backend._run_segmentation.call_args.args[0], y)


@pytest.mark.parametrize("rate", [16000, 48001, 96001, 192001])
def test_spleeter_uses_a_representable_native_clock(rate):
    sep = object.__new__(SpleeterSeparator)
    original = np.full(rate, 0.05, dtype="f4")

    def process(samples, sample_rate):
        assert sample_rate == (rate if lcm(rate, 44100) < 2**31 else 44100)
        assert samples.shape == (2, sample_rate)
        stem = SimpleNamespace(data=np.full((2, 44100), 0.05, dtype="f4"))
        return SimpleNamespace(sample_rate=44100, stems=[stem, stem])

    sep._separator = SimpleNamespace(process=process)
    for x in sep.separate(original, np.int32(rate)):
        assert len(x) == rate
        np.testing.assert_allclose(x[100:-100], 0.05, atol=0.001)
    sep._separator = Mock()
    sep._separator.process.return_value = SimpleNamespace(
        sample_rate=10**100, stems=[None, None]
    )
    with pytest.raises(ModelError, match="采样率"):
        sep.separate(original, rate)


@pytest.mark.integration
def test_real_spleeter_does_not_silence_high_coprime_rate():
    if os.getenv("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run the Spleeter fixture")
    from bvr.models.storage import default_models_dir

    root = default_models_dir() / "spleeter"
    sep = SpleeterSeparator(root / "vocals.int8.onnx", root / "accompaniment.int8.onnx")
    rate = 96001
    y = (0.05 * np.sin(2 * np.pi * 333 * np.arange(rate) / rate)).astype("f4")
    a, b = sep.separate(y, rate)
    assert len(a) == len(b) == rate and np.std(a + b) > 0.02
