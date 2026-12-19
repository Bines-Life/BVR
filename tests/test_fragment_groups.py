"""A good reconstructed sum is insufficient evidence to remove a speaker."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.fragment_evidence import complementary, same_talker, single_voices
from bvr.decomposer.fragment_groups import owners
from bvr.decomposer.types import _SpeechCandidate


def track(x, name=None):
    return _SpeechCandidate(x, ((0.0, 2.0, 1.0),), np.ones(2), 1.0, (), speaker_id=name)


def test_group_assignment_preserves_every_identity_and_rejects_mixed_old_track():
    a, b = np.random.default_rng(10).normal(size=(2, 2000))
    proposal = [track(b, "B"), track(a, "A")]
    first, second = np.split(a, 2)
    old = [
        track(np.pad(first, (0, 1000)), "A"),
        proposal[0],
        track(np.pad(second, (1000, 0))),
    ]
    assert owners(old, proposal) == [1, 0, 1]
    assert owners([*old[:2], replace(old[2], speaker_id="C")], proposal) is None
    assert owners([*old[:2], track(a + b)], proposal) is None
    assert (
        owners([*old[:2], replace(old[2], identity_ambiguous=True)], proposal) is None
    )
    assert owners([*old, track(-b)], proposal) is None


def test_additive_group_rejects_a_cancelled_utterance():
    x, other = np.random.default_rng(2).normal(size=(2, 4800))
    a, b = np.split(x, 2)
    pieces = [np.pad(a, (0, len(b))), np.pad(b, (len(a), 0))]
    assert complementary(pieces, x, 1000)
    other[:1800] = other[2400:] = 0
    assert not complementary([pieces[0] + other, pieces[1] - other], x, 1000)


def test_a_short_exclusive_word_cannot_disappear_into_a_longer_speaker():
    first, second, short = np.zeros((3, 2600))
    first[:1000] = second[1000:2200] = short[2200:] = 0.03
    embedder = SimpleNamespace(embed=lambda x, rate: np.ones(2))
    engine = SimpleNamespace(sample_rate=1000, _embedder=embedder)
    assert not same_talker(
        engine, [first, second, short], first + second + short, [], True
    )


def test_matching_long_phrases_do_not_excuse_an_omitted_word():
    a, b = np.zeros((2, 2400))
    a[:1200] = b[1200:] = 0.04
    proposal = a + b
    proposal[300:600] = 0
    e = SimpleNamespace(sample_rate=1000)
    assert not same_talker(e, [a, b], proposal, [], False)


@pytest.mark.parametrize("extra_slot", [False, True])
def test_a_second_talker_in_the_last_window_vetoes_a_join(extra_slot):
    seen = []

    def local_activity(signals, offset):
        seen.append(len(signals[0]))
        labels = np.zeros((2, 100, 3), dtype=bool)
        labels[:, :65, 1] = True
        if extra_slot and len(seen) == 3:
            labels[1, 65:90, 2] = True
        return labels, None, 0.08

    e = SimpleNamespace(
        sample_rate=1000, _diarizer=SimpleNamespace(local_activity=local_activity)
    )
    assert single_voices(e, [np.ones(16000)] * 2) != extra_slot
    assert seen == [8000] * 3
