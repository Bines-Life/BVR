from __future__ import annotations

import numpy as np
import pytest

from bvr.audio import AudioData, load_audio, normalize_level, rms_dbfs
from bvr.errors import AudioLoadError


def test_stereo_is_downmixed_and_resampled() -> None:
    sample_rate = 48000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    left = 0.4 * np.sin(2 * np.pi * 220 * time)
    right = 0.2 * np.sin(2 * np.pi * 220 * time)
    audio = load_audio((np.column_stack([left, right]), sample_rate))
    assert audio.sample_rate == 16000
    assert audio.source_sample_rate == 48000
    assert audio.source_channels == 2
    assert len(audio.samples) == 16000
    assert audio.samples.dtype == np.float32
    assert audio.clipping_ratio == 0.0


def test_direct_array_without_rate_is_rejected() -> None:
    with pytest.raises(AudioLoadError, match="采样率"):
        load_audio(np.zeros(16000, dtype=np.float32))


def test_audio_data_is_reused_at_target_rate() -> None:
    source = AudioData(
        samples=np.linspace(-0.2, 0.2, 16000, dtype=np.float32),
        sample_rate=16000,
        source_sample_rate=16000,
    )
    assert load_audio(source) is source


def test_normalize_level_sets_rms_without_exceeding_peak_ceiling() -> None:
    samples = np.linspace(-0.02, 0.02, 16000, dtype=np.float32)
    normalized = normalize_level(samples, target_rms_dbfs=-20.0, peak_ceiling_dbfs=-1.0)
    measured = rms_dbfs(normalized)
    assert measured is not None
    assert measured == pytest.approx(-20.0, abs=0.2)
    assert float(np.max(np.abs(normalized))) <= 10 ** (-1.0 / 20.0) + 1e-6


def test_silence_stays_silent() -> None:
    normalized = normalize_level(np.zeros(1000, dtype=np.float32))
    assert np.array_equal(normalized, np.zeros(1000, dtype=np.float32))
