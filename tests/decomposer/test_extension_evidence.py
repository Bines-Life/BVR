"""旧选区之外的短音需有全轨和局部一致的独立声源证据。"""

from dataclasses import replace

import numpy as np
import pytest

from bvr.decomposer.extension_evidence import confirms_extensions
from bvr.decomposer.types import _SpeechCandidate
from bvr.errors import ModelError

RATE = 16_000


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


def test_recheck_offsets_and_residual_with_same_input_clock(tracks):
    old, new = tracks
    witness = Witness()
    assert confirms_extensions(witness, old, new)
    assert len(witness.calls) == 2
    witness = Witness()
    r = new.audio * 0.03
    assert confirms_extensions(witness, old, new, residual=r)
    assert len(witness.calls) == 4
    for i, y in enumerate([new.audio, new.audio + r]):
        np.testing.assert_array_equal(witness.calls[2 * i], y)
        np.testing.assert_array_equal(
            witness.calls[2 * i + 1], np.pad(y, (12800, 6400))
        )


def test_no_new_voice_skips_all_models_even_when_labels_change(tracks):
    old, new = tracks
    witness = Witness()
    assert confirms_extensions(witness, old, old)
    assert confirms_extensions(witness, old, replace(new, audio=old.audio))
    assert not witness.calls
    assert not confirms_extensions(None, old, new)
    assert not confirms_extensions(object(), old, new)


@pytest.mark.parametrize("call", [1, 2, 3, 4])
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

    assert not confirms_extensions(
        Witness(corrupt), old, new, residual=new.audio * 0.02
    )


@pytest.mark.parametrize(
    "fault",
    [
        "swap",
        "negative",
        "louder_rival",
        "duplicate",
        "no_agreement",
        "bad_tail",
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
    ):
        assert not confirms_extensions(witness, old, replace(new, audio=bad))
        assert not confirms_extensions(witness, replace(old, audio=bad), new)
        assert not confirms_extensions(witness, old, new, residual=bad)
    assert not witness.calls
