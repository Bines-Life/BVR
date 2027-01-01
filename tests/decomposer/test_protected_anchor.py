"""保护四人复核前已经隔离的说话人。"""

import numpy as np
import pytest

from bvr.decomposer import protected_anchor
from bvr.decomposer.band_coverage import preserves_speech_bands
from bvr.decomposer.guide_coverage import preserves_speech
from bvr.decomposer.protected_anchor import protect_anchor

RATE = 16000


def _tone(freq, length=RATE + 71):
    t = np.arange(length) / RATE
    return (0.1 * np.sin(2 * np.pi * freq * t)).astype("float32")


@pytest.mark.parametrize("fade", [0, 0.0625, 15, 80, 1000])
@pytest.mark.parametrize("where", ["first", "middle", "last"])
@pytest.mark.parametrize("gain", [-1, 0, 0.2])
def test_weak_transient_needs_minimal_protection_and_no_new_speech(where, fade, gain):
    old = _tone(270)
    old[3600:4400] = 0
    lo = {"first": 0, "middle": 8000, "last": len(old) - 160}[where]
    gap = slice(lo, lo + 160)
    old[gap] *= 0.06
    proposal = old.copy()
    proposal[gap] *= gain
    proposal[11900:12900] *= 0.9
    a, b = old.copy(), proposal.copy()
    old.flags.writeable = proposal.flags.writeable = False

    assert not preserves_speech(old, proposal, RATE)
    result = protect_anchor(old, proposal, rate=RATE, fade_ms=fade)
    assert result is not None
    assert result.shape == old.shape and result.dtype == np.float32
    assert preserves_speech(old, result, RATE)
    assert preserves_speech_bands(old, result, RATE)
    assert np.all(np.minimum(a, b) <= result)
    assert np.all(result <= np.maximum(a, b))
    np.testing.assert_allclose(result[gap], old[gap] * 0.55, atol=3e-7)
    np.testing.assert_array_equal(result[11900:12900], b[11900:12900])
    np.testing.assert_array_equal(result[3600:4400], 0)
    np.testing.assert_array_equal(old, a)
    np.testing.assert_array_equal(proposal, b)


@pytest.mark.parametrize("primary,missing", [(200, 4200), (5300, 250)])
def test_strong_carrier_cannot_mask_a_word_in_another_band(primary, missing):
    proposal = _tone(primary)
    old = proposal.copy()
    old[8000:9280] += _tone(missing, 1280) * (0.2 * np.hanning(1280))
    assert preserves_speech(old, proposal, RATE)
    assert not preserves_speech_bands(old, proposal, RATE)
    actual = protect_anchor(old[::-1], proposal[::-1], rate=RATE, fade_ms=15)
    assert actual is not None
    assert preserves_speech_bands(old[::-1], actual, RATE)
    assert preserves_speech(old[::-1], actual, RATE)


def test_valid_proposal_is_not_blended_and_missing_syllables_are_recovered():
    old = np.full(RATE + 31, 0.003, dtype="f")
    old[:160] = 0.5
    proposal = old.copy()
    proposal[3000:4000] *= 0.9
    np.testing.assert_array_equal(
        protect_anchor(old, proposal, rate=RATE, fade_ms=15), proposal
    )
    proposal[-1280:] = 0
    actual = protect_anchor(old, proposal, rate=RATE, fade_ms=15)
    assert actual is not None
    assert preserves_speech(old, actual, RATE)
    np.testing.assert_allclose(actual[-1280:], old[-1280:] * 0.55, atol=1e-7)


@pytest.mark.parametrize("field", ["rate", "fade_ms"])
@pytest.mark.parametrize(
    "value", [True, None, np.inf, -1, np.timedelta64(1, "ns"), np.array([16000])]
)
def test_invalid_settings_are_not_a_source_of_evidence(field, value):
    old = _tone(280)
    assert (
        protect_anchor(old, old, **{"rate": RATE, "fade_ms": 15, field: value}) is None
    )


def test_abstains_without_an_already_aligned_voice():
    old = _tone(370)
    for invalid in (
        np.ma.array(old),
        old[:1000],
        old[:, None],
        old.astype(np.int16),
        old * np.nan,
        old * 0,
        -old,
        old * 2,
        _tone(345),
    ):
        assert protect_anchor(old, invalid, rate=RATE, fade_ms=15) is None
        assert protect_anchor(invalid, old, rate=RATE, fade_ms=15) is None
    for n in (1279, 8 * RATE + 1):
        x = _tone(390, n)
        assert protect_anchor(x, x, rate=RATE, fade_ms=15) is None


def test_filter_neighbours_still_have_to_pass_the_final_evidence_check(monkeypatch):
    y = _tone(250)
    monkeypatch.setattr(
        protected_anchor, "preserves_speech_bands", lambda *_, **__: False
    )
    assert protect_anchor(y, y, rate=RATE, fade_ms=15) is None


@pytest.mark.parametrize("prefix", [0, 1, 7, 39, 40, 41, 79, 80, 87])
@pytest.mark.parametrize("width", [160, 1280])
def test_between_grid_consonant_is_still_protected(prefix, width):
    n = 2 * RATE + 71
    t = np.arange(n) / RATE
    old = (0.15 * np.sin(2 * np.pi * 2800 * t)).astype("f")
    region = slice(RATE + prefix, RATE + prefix + width)
    old[region] = 0.008 * np.sin(2 * np.pi * 3800 * t[region])
    new = old.copy()
    new[region] = 0
    assert not preserves_speech(old, new, RATE, all_offsets=True)
    actual = protect_anchor(old, new, rate=RATE, fade_ms=15)
    assert actual is not None
    assert preserves_speech(old, actual, RATE, all_offsets=True)
    assert preserves_speech_bands(old, actual, RATE, all_offsets=True)
    assert old[region] @ actual[region] >= 0.5 * (old[region] @ old[region])


def test_new_peak_cannot_raise_the_original_silence_floor():
    old = np.zeros(RATE, dtype="f")
    old[40:200] = 1.0
    old[-160:] = 0.0095
    new = old.copy()
    new[-160:] = 0
    # 原半步峰能量为120，连续峰能量为160，尾部位于两者的万分之一之间。
    assert not preserves_speech(old, new, RATE)
    assert not preserves_speech(old, new, RATE, all_offsets=True)
    result = protect_anchor(old, new, rate=RATE, fade_ms=15)
    assert result is not None
    assert preserves_speech(old, result, RATE)
    assert not np.any(result[2800:6400])


def test_80ms_syllable_between_steps_is_not_hidden_by_two_spikes():
    x = np.full(RATE, 0.0005, dtype="f")
    x[8490] = x[9802] = 0.8
    y = x.copy()
    y[8500:9780] = 0
    assert preserves_speech(x, y, RATE)
    assert not preserves_speech(x, y, RATE, all_offsets=True)
    actual = protect_anchor(x, y, rate=RATE, fade_ms=15)
    assert actual is not None
    assert preserves_speech(x, actual, RATE, all_offsets=True)


@pytest.mark.parametrize("frequency", [3900, 5100, 6300])
def test_consonant_hidden_by_both_a_carrier_and_the_window_grid(frequency):
    time = np.arange(RATE * 2) / RATE
    low = 0.1 * np.sin(2 * np.pi * 230 * time)
    high = 0.13 * np.sin(2 * np.pi * frequency * time)
    hole = slice(12040, 12200)
    high[hole] *= 0.07
    old = (high + low).astype("f")
    new = old.copy()
    new[hole] = low[hole]
    assert preserves_speech(old, new, RATE, all_offsets=True)
    assert preserves_speech_bands(old, new, RATE)
    assert not preserves_speech_bands(old, new, RATE, all_offsets=True)
    recovered = protect_anchor(old, new, rate=RATE, fade_ms=15)
    assert recovered is not None
    assert preserves_speech_bands(old, recovered, RATE, all_offsets=True)
