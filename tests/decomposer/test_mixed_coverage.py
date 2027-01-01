"""Physical support for high-band corrections and secondary voices."""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.band_coverage import band_signals
from bvr.decomposer.mixed_coverage import protect_mixed, single_voice

RATE = 16000


def _example(gain=0.4):
    t = np.arange(2 * RATE) / RATE
    envelope = np.zeros(len(t))
    envelope[:RATE] = np.hanning(RATE)
    low = 0.05 * np.sin(2 * np.pi * 320 * t) * envelope
    high = 0.015 * np.sin(2 * np.pi * 4850 * t) * envelope
    x = (low + high).astype("f")
    empty = np.zeros_like(x)
    old = np.stack([empty, x, empty])
    stems = np.stack([empty, empty, empty, low + gain * high]).astype("f")
    return x, old, stems


def test_restore_only_the_existing_upper_band_and_reverify():
    x, old, stems = _example()
    before = stems.copy()
    y = protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15)
    np.testing.assert_array_equal(stems, before)
    np.testing.assert_array_equal(y[stems[3] == 0], 0)
    low, high = band_signals(np.stack([x, stems[3], y]), RATE)
    assert np.linalg.norm(low[2] - low[1]) < 0.01 * np.linalg.norm(low[1])
    assert high[2] @ high[0] / (high[0] @ high[0]) == pytest.approx(0.55, abs=0.01)
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems) is None
    )
    stems[3] = y
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems)
        is not None
    )


@pytest.mark.parametrize(
    "defect",
    ["missing", "inverted", "unrelated", "too_weak", "competing", "wrong_track"],
)
def test_do_not_use_missing_or_other_speakers_treble(defect):
    gain = {"missing": 0.0, "inverted": -0.4, "too_weak": 0.1}.get(defect, 0.4)
    x, old, stems = _example(gain)
    if defect in ("unrelated", "competing"):
        t = np.arange(len(x)) / RATE
        visitor = 0.02 * np.sin(2 * np.pi * 5880 * t)
        x = x + visitor
        if defect == "competing":
            stems[2] = visitor
    if defect == "wrong_track":
        stems[[2, 3]] = stems[[3, 2]]
    assert protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15) is None


def test_distributing_a_word_to_unconfirmed_rivals_cannot_claim_coverage():
    x, old, stems = _example(1.0)
    stems[[2, 3]] = stems[[3, 2]]
    # A new recipient cannot claim the full word even with perfect estimates.
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems) is None
    )
    # An extra copy on another speaker cannot certify this recipient.
    old[0] = old[1]
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems) is None
    )
    old[0] = 0
    # If the same recipient already carried this word, its independent
    # estimate still has to confirm the credited signal.
    old[2] = old[1]
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems)
        is not None
    )
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems * 0)
        is None
    )


@pytest.mark.parametrize(
    "begin,ms,amp", [(0, 10, 0.6), (15001, 80, 0.14), (2 * RATE - 160, 10, 0.6)]
)
def test_stable_side_voice_can_diminish_but_cannot_grow(begin, ms, amp):
    t = np.arange(2 * RATE) / RATE
    x = (0.04 * np.cos(2 * np.pi * 500 * t)).astype("f")
    secondary = np.zeros_like(x)
    section = slice(begin, begin + ms * 16)
    secondary[section] = amp * x[section]

    def split(y):
        if len(y) == len(x):
            return np.stack([secondary, y - secondary])
        alternate = np.pad(secondary, (12800, 6400))
        return np.stack([y - alternate, alternate])

    pair = SimpleNamespace(separate_cached=split)
    assert single_voice(pair, x, x + secondary, RATE) is not None
    assert single_voice(pair, x, x - secondary, RATE) is None
    assert single_voice(pair, x, np.zeros_like(x), RATE) is None


@pytest.mark.parametrize("dc", [0.0, 0.00025, -0.00025])
def test_same_phrase_with_no_new_leakage_is_not_a_second_speaker(dc):
    # Quiet voice, repeated syllables and the same microphone offset in each input.
    t = np.arange(RATE) / RATE
    syllable = 0.002 * np.sin(2 * np.pi * 190 * t) + 0.001 * np.sin(2 * np.pi * 380 * t)
    voice = np.tile(np.hanning(RATE) * syllable, 2).astype("f")
    y = voice + dc
    later = np.zeros_like(y)
    later[20000:22560] = voice[4000:6560] * 0.18

    def separated(padded):
        shifted = later if len(padded) == len(y) else np.pad(later, (12800, 6400))
        return np.stack([padded - shifted, shifted])

    pair = SimpleNamespace(separate_cached=separated)
    assert single_voice(pair, y, y, RATE) is not None
    assert single_voice(pair, y, y - later, RATE) is None


def test_faint_word_cannot_disappear_at_an_unrelated_peak():
    x, old, stems = _example(1.0)
    t = np.arange(RATE // 8) / RATE
    extra = 0.00085 * np.sin(2 * np.pi * 360 * t)
    old[1, -len(t) :] += extra
    x[-len(t) :] += extra
    assert protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15) is None


def test_do_not_amplify_a_competing_burst_in_the_fade():
    t = np.arange(RATE) / RATE
    low = 0.05 * np.cos(2 * np.pi * 220 * t)
    high = 0.015 * np.cos(2 * np.pi * 4800 * t)
    scale = np.interp(
        t, [0, 0.395, 0.405, 0.445, 0.455, 1], [0.61, 0.61, 0.42, 0.42, 0.61, 0.61]
    )
    old = (low + high).astype("f")
    new = (low + high * scale).astype("f")
    competitor = (0.03 * np.sin(2 * np.pi * 4500 * t) * (t >= 0.57)).astype("f")
    mute = np.zeros_like(old)
    before = np.stack((competitor, old, mute))
    proposal = np.stack((competitor, mute, mute, new))
    assert (
        protect_mixed(old + competitor, before, proposal, 0, rate=RATE, fade_ms=15)
        is not None
    )
    assert (
        protect_mixed(old + competitor, before, proposal, 0, rate=RATE, fade_ms=80)
        is None
    )


def test_two_previous_rivals_cannot_pool_disjoint_evidence_for_a_transfer():
    x, old, stems = _example(1)
    # The two other old voices each carried only part of this word, at
    # distinct times. No one of them accounts for its full reassignment.
    old[0, :8000] = 0.26 * x[:8000]
    old[2, 8000:] = 0.26 * x[8000:]
    stems[2] = x
    stems[3] = 0
    assert (
        protect_mixed(x, old, stems, 0, rate=RATE, fade_ms=15, witnesses=stems) is None
    )


def test_only_the_other_old_stems_can_confirm_a_cancelled_estimate():
    x, old, stems = _example(1)
    old[2] = -old[1]
    stems[:] = 0
    silent = np.zeros_like(x)
    assert protect_mixed(silent, old, stems, 0, rate=RATE, fade_ms=0) is not None
    # An opposed observation from a new voice is not a cancellation between old ones.
    old[2] = 0
    stems[2] = -old[1]
    assert protect_mixed(silent, old, stems, 0, rate=RATE, fade_ms=0) is None


@pytest.mark.parametrize("retained", [0.129999, 0.130001, 0.25, 0.4])
@pytest.mark.parametrize("offset", [-1600, 1600])
def test_another_turn_cannot_certify_a_quiet_word_moving_to_a_neighbour(
    retained, offset
):
    t = np.arange(2 * RATE) / RATE
    voice = (0.04 * np.sin(2 * np.pi * 320 * t)).astype("f")
    section = slice(RATE, RATE + 1280)
    voice[section] *= 0.08
    old = np.zeros((3, len(voice)), "f")
    old[1] = voice
    # This person carried the same sound immediately before or after the word.
    old[2, RATE + offset : RATE + offset + 1280] = voice[section]
    proposed = np.vstack((old, np.zeros_like(voice)))
    proposed[1, section] *= retained
    proposed[2, section] += (1 - retained) * voice[section]
    assert (
        protect_mixed(
            old.sum(0), old, proposed, 0, rate=RATE, fade_ms=15, witnesses=proposed
        )
        is None
    )


@pytest.mark.parametrize("source", [0, 2])
def test_no_double_credit_for_a_partially_retained_voice(source):
    x, old, after = _example(1)
    old[1] = 0.75 * x
    old[source] = 0.25 * x
    after[3] = 0
    after[source] = 0.15 * x
    after[1] = 0.25 * x
    after[2 - source] = 0.6 * x
    # Although the first two owners jointly keep more than half of
    # the larger old share, they have lost most of their common sound.
    assert protect_mixed(x, old, after, source, rate=RATE, fade_ms=15) is None
