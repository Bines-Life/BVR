"""旧选区之外的短音需有全轨和局部一致的独立声源证据。"""

from dataclasses import replace

import numpy as np
import pytest

from bvr.decomposer.extension_evidence import _short_sums, confirms_extensions
from bvr.decomposer.types import _SpeechCandidate
from bvr.errors import ModelError

RATE = 16_000


@pytest.mark.parametrize("length", [159, 160, 161, 319, 320, 321, 16079])
def test_short_window_sums_retain_the_quiet_tail_after_a_peak(length):
    values = np.full(length, 1e-24)
    values[0] = 1
    expected = [values[i : i + 160].sum() for i in range(length - 159)]
    np.testing.assert_allclose(_short_sums(values), expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "ms,db", [(10, -6), (40, -10), (80, -15), (120, -16), (240, -24)]
)
@pytest.mark.parametrize("position", ["start", "middle", "end"])
@pytest.mark.parametrize("begin", [1, 1.5])
def test_short_speaker_change_cannot_hide_under_a_louder_syllable(
    ms, db, position, begin
):
    t = np.arange(2 * RATE) / RATE
    voice = 0.05 * np.sin(2 * np.pi * 190 * t)
    boundary = round(RATE * begin)
    old = _SpeechCandidate(voice.copy(), ((0, begin, 1),), np.ones(2), 1, ("test",))
    old.audio[boundary:] = 0
    width = ms * 16
    start = {
        "start": boundary,
        "middle": (boundary + len(t)) // 2,
        "end": len(t) - width,
    }[position]
    gap = slice(start, start + width)
    voice[gap] = 0.05 * 10 ** (db / 20) * np.sin(2 * np.pi * 280 * t[gap])
    proposed = replace(old, audio=voice, clips=((0, 2, 1),))

    def other_speaker(n, pair):
        # 两次偏移都把短句完整分给另一人，整段相加仍逐点等于输入。
        i = start + (12800 if n % 2 == 0 else 0)
        pair[:, i : i + width] = pair[::-1, i : i + width]
        return pair

    assert not confirms_extensions(Witness(other_speaker), old, proposed)
    assert confirms_extensions(Witness(), old, proposed)


def test_a_short_second_voice_cannot_overlap_the_new_utterance(tracks):
    old, new = tracks
    rival = np.zeros_like(new.audio)
    rival[-1280:] = np.roll(new.audio[-1280:], 144) * 0.25
    proposed = replace(new, audio=new.audio + rival)

    def concurrent(n, pair):
        padding = (0, 0) if n == 1 else (12800, 6400)
        pair[1] = np.pad(rival, padding)
        pair[0] -= pair[1]
        return pair

    assert not confirms_extensions(Witness(concurrent), old, proposed)


def test_low_level_short_extension_requires_a_witness_even_when_320ms_is_quiet(tracks):
    first, second = tracks
    voice = np.full(2 * RATE, 0.1)
    voice[RATE:] = 0
    old = replace(first, audio=voice, clips=((0, 1, 1),))
    tail = voice.copy()
    tail[-1280:] = 0.1 * 10 ** (-35 / 20)
    proposed = replace(second, audio=tail)
    assert not confirms_extensions(None, old, proposed)
    assert confirms_extensions(Witness(), old, proposed)
    tail[-1280:] = 0.1 * 10 ** (-45 / 20)
    assert confirms_extensions(None, old, proposed)


@pytest.mark.parametrize("offset", [20, 40, 60])
@pytest.mark.parametrize("fault", ["switch", "lost", "overlap", "phase", "quiet"])
def test_weak_10ms_extension_between_louder_frames(tracks, offset, fault):
    old, new = tracks
    voice = np.full(2 * RATE, 0.05)
    old = replace(old, audio=voice.copy(), clips=((0, 1, 1),))
    old.audio[RATE:] = 0
    start = 22560 + offset
    if fault == "quiet":
        voice[RATE:] = 0
    voice[start : start + 160] = 0.05 * 10 ** ((-39 if fault == "quiet" else -35) / 20)
    proposed = replace(new, audio=voice)

    def conflict(n, pair):
        if n != 2:
            return pair
        burst = slice(start + 12800, start + 12800 + 160)
        if fault == "switch":
            pair[:, burst] = pair[::-1, burst]
        elif fault == "lost":
            pair[0, burst] *= 0.80
        elif fault == "overlap":
            pair[1, burst] = pair[0, burst] * 0.15
        else:
            pair[0, burst] *= -1
        return pair

    assert confirms_extensions(Witness(), old, proposed)
    separator = None if fault == "quiet" else Witness(conflict)
    assert not confirms_extensions(separator, old, proposed)


@pytest.fixture
def tracks():
    voice = np.random.default_rng(549).normal(0, 0.04, 2 * RATE).astype("f")
    candidate = _SpeechCandidate(
        voice, ((0, 2, 1),), np.array([0.5, 0.5]), 1, ("test",)
    )
    old = replace(candidate, audio=voice.copy(), clips=((0.2, 0.5, 1), (1.2, 1.6, 1)))
    # 分离器在旧选区之外也可能留有数字底噪，不能从非零样本推断选区。
    for s in (slice(0, 3200), slice(8000, 19200), slice(25600, None)):
        old.audio[s] = 1e-9
    old.audio.setflags(write=False)
    voice.setflags(write=False)
    return old, candidate


class Witness:
    def __init__(self, fault=None):
        self.calls = []
        self.fault = fault

    def separate_cached(self, padded):
        self.calls.append(padded.copy())
        pair = np.stack((padded, np.zeros_like(padded)))
        if self.fault:
            return self.fault(len(self.calls), pair)
        # 不同调用的槽号不能直接比较。
        return pair[::-1] if len(self.calls) % 2 == 0 else pair


def test_recheck_offsets_with_same_input_clock(tracks):
    old, new = tracks
    witness = Witness()
    assert confirms_extensions(witness, old, new)
    assert len(witness.calls) == 2
    np.testing.assert_array_equal(witness.calls[0], new.audio)
    np.testing.assert_array_equal(witness.calls[1], np.pad(new.audio, (12800, 6400)))


def test_no_new_voice_skips_all_models_even_when_labels_change(tracks):
    old, new = tracks
    witness = Witness()
    assert confirms_extensions(witness, old, old)
    assert confirms_extensions(witness, old, replace(new, audio=old.audio))
    assert not witness.calls
    assert not confirms_extensions(None, old, new)
    assert not confirms_extensions(object(), old, new)


@pytest.mark.parametrize("call", [1, 2])
@pytest.mark.parametrize("start", [0, 8000, 19100, 31840])
def test_any_new_span_can_reveal_another_voice_including_last_window(
    tracks, call, start
):
    old, new = tracks

    def corrupt(n, pair):
        if n == call:
            loc = start + (12800 if n % 2 == 0 else 0)
            pair[1, loc : loc + 100] = 0.1
        return pair

    assert not confirms_extensions(Witness(corrupt), old, new)


@pytest.mark.parametrize(
    "fault",
    [
        "swap",
        "negative",
        "louder_rival",
        "duplicate",
        "no_agreement",
        "bad_tail",
        "overflow",
        "nan",
        "mask",
        "missing",
        "integer",
        "shape",
        "model",
    ],
)
def test_invalid_or_conflicting_evidence_cannot_authorize_a_word(tracks, fault):
    old, new = tracks

    def corrupt(n, pair):
        if n == 1:
            return pair
        loc = slice(12800, 16000)
        if fault == "swap":
            pair[:, loc] = pair[::-1, loc]
        elif fault == "negative":
            pair[0, loc] *= -1
        elif fault == "louder_rival":
            pair[1, 16000:20800] = 1
        elif fault == "duplicate":
            return np.stack((pair[0], 0.001 * pair[0]))
        elif fault == "no_agreement":
            pair[0, loc] = np.roll(pair[0, loc], 100)
        elif fault == "bad_tail":
            pair[1, -1] = np.inf
        elif fault == "overflow":
            return np.sign(pair) * np.finfo(np.float64).max
        elif fault == "nan":
            pair[0, loc] = np.nan
        elif fault == "mask":
            return np.ma.array(pair)
        elif fault == "missing":
            return None
        elif fault == "integer":
            return pair.astype(int)
        elif fault == "shape":
            return pair[:, :-1]
        elif fault == "model":
            raise ModelError("missing local model")
        return pair

    assert not confirms_extensions(Witness(corrupt), old, new)


@pytest.mark.parametrize(
    "clips",
    [
        (),
        ((0, 3, 1),),
        ((0.9, 0.3, 1),),
        ((0.2, 0.2, 1),),
        ((0, np.nan, 1),),
        ((0, True, 1),),
        ((-0.00001, 1, 1),),
    ],
)
def test_clip_errors_rejected_before_check(tracks, clips):
    old, new = tracks
    witness = Witness()
    assert not confirms_extensions(witness, replace(old, clips=clips), new)
    assert not confirms_extensions(witness, old, replace(new, clips=clips))
    assert not witness.calls


def test_cannot_hide_extra_audio_by_reusing_old_selection(tracks):
    old, new = tracks
    witness = Witness()
    assert not confirms_extensions(witness, old, replace(new, clips=old.clips))
    assert not confirms_extensions(witness, old, new, rate=8000)
    for bad in (
        np.ma.array(new.audio),
        new.audio[:100],
        new.audio[:, None],
        new.audio.astype(int),
        new.audio * np.nan,
        np.sign(new.audio) * np.finfo(np.float64).max,
    ):
        assert not confirms_extensions(witness, old, replace(new, audio=bad))
        assert not confirms_extensions(witness, replace(old, audio=bad), new)
    assert not witness.calls
