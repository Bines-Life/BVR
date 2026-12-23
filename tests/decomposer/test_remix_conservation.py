"""Never excuse a missing utterance just because two other speakers are kept intact."""

import numpy as np

from bvr.decomposer.remix_checks import survives_exclusions
from bvr.decomposer.remix_conservation import anchored_fit, retains_fragments
from bvr.decomposer.remix_partition import partition


def test_anchor_exception_needs_the_same_preexisting_hole_and_both_witnesses():
    rng = np.random.default_rng(22)
    rate = 16000
    wave = rng.normal(0, 0.08, (3, rate * 8)).astype("float32")
    mix = wave.sum(0)
    tile = slice(2 * 5120, 3 * 5120)
    target = wave.copy()
    target[0, tile] = 0
    assert anchored_fit(mix, target, target, wave, wave, [0], rate)
    assert not anchored_fit(mix, wave, target, wave, wave, [0], rate)
    assert not anchored_fit(mix, target, target, wave, target, [0], rate)
    assert not anchored_fit(mix, target, target, wave, wave, [2], rate)


def test_a_whole_quiet_fragment_cannot_be_deleted_in_an_otherwise_good_join():
    rng = np.random.default_rng(21)
    rate = 16000
    a = rng.standard_normal(rate * 4).astype("float32")
    b = np.zeros_like(a)
    tile = slice(25000, 30000)
    b[tile] = 0.2 * a[tile]
    a[tile] = 0
    assert retains_fragments([a, b], a + b, rate)
    assert not retains_fragments([a, b], a, rate)


def test_a_spare_channel_must_not_reveal_a_short_fourth_voice():
    rng = np.random.default_rng(7)
    rate = 16000
    s = rng.standard_normal((3, rate * 8)).astype("float32")
    extra = np.zeros_like(s[0])
    extra[5120:10240] = 0.6 * rng.standard_normal(5120)
    pieces = np.stack([s[0] * 0.4, s[1], s[2], s[0] * 0.6])
    assert partition(pieces, s[[2, 0, 1]], 3) == (0, 1, 2, 0)

    class Witness:
        def __init__(self, residual):
            self.spare = residual
            self.i = 0

        def separate(self, x):
            keep = [j for j in range(3) if j != self.i]
            self.i += 1
            return np.stack([s[keep[1]], self.spare, s[keep[0]]])

    assert survives_exclusions(s.sum(0), s, s, Witness(np.zeros_like(extra)), rate)
    # The fourth voice is small on the whole recording but owns a local word.
    assert not survives_exclusions(s.sum(0) + extra, s, s, Witness(extra), rate)
