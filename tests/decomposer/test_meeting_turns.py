from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.conditioned_turns import _guide_activity
from bvr.decomposer.turn_observation import follow_cues, observed_turns
from bvr.decomposer.turn_sources import check_pairs


def test_anchor_assignment_survives_channel_permutation_but_not_swapped_words():
    rate = 16000
    rng = np.random.default_rng(51)
    a, b = rng.normal(0, 0.08, (2, 3 * rate)).astype("float32")
    a[rate : 2 * rate] = 0
    b[:rate] = 0
    y = np.stack((a, b))
    mix = y.sum(0)
    anchors = np.stack(
        (
            np.arange(len(mix)) < rate,
            (np.arange(len(mix)) >= rate) & (np.arange(len(mix)) < 2 * rate),
        )
    )
    np.testing.assert_array_equal(follow_cues(mix, y[::-1], anchors, rate), y)
    swap = y.copy()
    swap[:, rate // 2 : rate] = swap[::-1, rate // 2 : rate]
    assert follow_cues(mix, swap, anchors, rate) is None


@pytest.mark.parametrize("swap", [False, True])
def test_pair_validation_catches_a_local_swap_even_when_sums_and_global_order_agree(
    swap,
):
    rng = np.random.default_rng(53)
    rate = 16000
    voices = rng.normal(0, 0.06, (2, 6 * rate)).astype("float32")
    mix = voices.sum(0)
    target = voices.copy()
    if swap:
        target[:, rate : rate + rate // 2] = voices[::-1, rate : rate + rate // 2]
    np.testing.assert_array_equal(target.sum(0), mix)

    def separate(query):
        np.testing.assert_array_equal(query, mix)
        return voices[::-1]

    engine = SimpleNamespace(
        sample_rate=rate, _pair_separator=SimpleNamespace(separate=separate)
    )
    assert check_pairs(engine, mix, target, np.ones_like(target)) is (not swap)


def test_three_acoustic_slots_on_an_old_mixture_are_not_three_people_without_repeatable_turns():
    rate = 16000
    centers = (np.arange(120) + 0.5) * 400

    def activity(_, offset):
        rows = np.zeros((1, 120, 3))
        rows[0, :60, 0] = 1
        rows[0, 35:95, 1] = 1
        rows[0, 75:, 2] = 1
        if offset:
            rows[0, :, 1:] = rows[0, :, 1:][::-1]
        return rows, centers.astype(int), 0.025

    engine = SimpleNamespace(
        sample_rate=rate,
        config=SimpleNamespace(max_speakers=5),
        _diarizer=SimpleNamespace(local_activity=activity),
    )
    assert observed_turns(engine, np.ones(48000, "float32"), 3) is None


def test_conditioned_split_requires_the_same_single_voice_on_every_read():
    rate = 16000
    centers = np.arange(100) * 640
    hop = 0.04

    def activity(_, offset):
        rows = np.zeros((3, 100, 3))
        rows[0, :, :] = 1
        rows[1:, :, 0] = 1
        rows[1 if not offset else 2, :30, 1] = 1
        return rows, centers, hop

    engine = SimpleNamespace(
        sample_rate=rate, _diarizer=SimpleNamespace(local_activity=activity)
    )
    x = np.zeros(4 * rate, "float32")
    guides = [SimpleNamespace(audio=x), SimpleNamespace(audio=x)]
    assert _guide_activity(engine, x, guides) is None
