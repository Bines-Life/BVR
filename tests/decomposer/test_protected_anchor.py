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
    monkeypatch.setattr(protected_anchor, "preserves_speech_bands", lambda *_: False)
    assert protect_anchor(y, y, rate=RATE, fade_ms=15) is None
