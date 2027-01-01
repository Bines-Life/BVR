"""短辅音被更响的低频或新增的高频盖住时，分频保留证据。"""

import numpy as np
import pytest

from bvr.decomposer.band_coverage import (
    band_signals,
    preserves_band,
    preserves_speech_bands,
)
from bvr.decomposer.guide_coverage import preserves_speech

RATE = 16_000


@pytest.mark.parametrize("carrier,word", [(350, 3780), (5200, 350)])
def test_lost_short_sound_is_hidden_in_total_energy(carrier, word):
    t = np.arange(RATE) / RATE
    current = 0.1 * np.sin(2 * np.pi * carrier * t)
    old = current.copy()
    loc = slice(9000, 10280)
    old[loc] += 0.02 * np.hanning(1280) * np.sin(2 * np.pi * word * t[loc])
    assert preserves_speech(old, current, RATE)
    assert not preserves_speech_bands(old, current, RATE)
    assert preserves_speech_bands(old, old.copy(), RATE)


def test_adding_absent_highs_keeps_the_old_voice_and_does_not_compare_noise():
    t = np.arange(RATE) / RATE
    old = 0.1 * np.sin(2 * np.pi * 250 * t)
    high = 0.01 * np.sin(2 * np.pi * 4200 * t)
    assert preserves_speech_bands(old, old + high, RATE)
    assert preserves_band(high * 0.001, -high, RATE, original=old)
    assert preserves_band(np.zeros_like(high), high, RATE, original=old)
    assert not preserves_band(high, -high, RATE, original=old)
    assert not preserves_band(high, -high, RATE, original=np.zeros_like(high))
    assert not preserves_speech_bands(np.zeros_like(old), high, RATE)
    for bad in (
        high * np.nan,
        np.ma.array(high),
        high[:-10],
        high[:, None],
        high.astype(int),
    ):
        assert not preserves_band(high, bad, RATE, original=old)
        assert not preserves_band(high, old, RATE, original=bad)
        assert not preserves_speech_bands(old, bad, RATE)
    for short in (old[:16], old[:1279]):
        assert not preserves_band(short, short, RATE, original=short)
        assert not preserves_speech_bands(short, short, RATE)


@pytest.mark.parametrize("peaks", [(1980,), (1980, 6100, 13730)])
def test_brief_full_band_peaks_do_not_hide_missing_fricatives(peaks):
    t = np.arange(RATE) / RATE
    current = 0.03 * np.sin(2 * np.pi * 300 * t)
    for start in peaks:
        current[start : start + 27] = 0.96 * np.hanning(27)
    old = current.copy()
    loc = slice(7300, 7940)
    old[loc] += 0.005 * np.hanning(640) * np.sin(2 * np.pi * 4500 * t[loc])
    assert preserves_speech(old, current, RATE)
    assert not preserves_speech_bands(old, current, RATE)


@pytest.mark.parametrize("carrier", [2400, 2800])
def test_stop_band_leakage_does_not_mask_a_short_high_consonant(carrier):
    t = np.arange(16079) / RATE
    current = 0.1 * np.sin(2 * np.pi * carrier * t)
    old = current.copy()
    loc = slice(6000, 6640)
    envelope = 0.1 * 10 ** (-23 / 20) * np.hanning(640)
    old[loc] += envelope * np.sin(2 * np.pi * 3610 * t[loc])
    assert preserves_speech(old, current, RATE)
    assert not preserves_speech_bands(old, current, RATE)


def test_power_threshold_uses_each_window_length_and_includes_final_sample():
    # 全频只有一个孤立的瞬态，带内末端短音的峰值不足它的 1%，
    # 但末窗功率高于全频最响窗的万分之一。仅最后一窗越过门槛。
    band = np.zeros(16079)
    band[-16:] = 0.003
    full = band.copy()
    full[0] = 1
    assert not preserves_band(band, -band, RATE, original=full)
    assert preserves_band(band, -band, RATE, original=full, relative_floor=0.0002)


@pytest.mark.parametrize("duration_ms", [10, 80])
def test_band_energy_can_require_either_window_length(duration_ms):
    band = np.zeros(RATE)
    full = band.copy()
    if duration_ms == 10:
        # 80ms 内的多个强瞬态会抬高长窗门槛，短窗仍保护单个爆破音。
        full[:1280:160] = 1
        band[6400:6560] = 0.0015
    else:
        # 持续弱音只在 80ms 窗内高于门槛。
        full[0] = 1
        band[6400:7680] = 0.0005
    assert not preserves_band(band, -band, RATE, original=full + band)
    assert preserves_band(band, band, RATE, original=full + band)


@pytest.mark.parametrize("gain", [1, -0.125, 0.0078125])
def test_projection_accepts_half_gain_on_read_only_non_native_strided_audio(gain):
    old = (gain * np.random.default_rng(756).normal(size=6000)).astype(">f4")[::-2]
    old.setflags(write=False)
    assert preserves_band(old, 0.5 * old, RATE, original=old)
    assert not preserves_band(old, 0.499 * old, RATE, original=old)
    assert preserves_speech_bands(old, 0.5 * old, RATE)


@pytest.mark.parametrize("count", [2, 3, 4])
def test_filtering_preserves_alignment_and_does_not_mix_or_mutate_rows(count):
    data = np.random.default_rng(844).normal(size=(count, RATE)).astype("f")
    before = data.copy()
    data.setflags(write=False)
    low, high = band_signals(data, RATE)
    np.testing.assert_array_equal(data, before)
    for row in range(count):
        isolated = band_signals(data[row : row + 1], RATE)
        for whole, single in zip((low, high), isolated, strict=True):
            np.testing.assert_array_equal(whole[row], single[0])
    with pytest.raises(ValueError):
        band_signals(data, 8000)
    with pytest.raises(ValueError):
        band_signals(np.ma.array(data), RATE)
