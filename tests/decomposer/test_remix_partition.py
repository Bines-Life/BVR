"""A good reconstruction alone must not allow a quiet utterance to change speakers."""

import numpy as np

from bvr.decomposer.remix_checks import follows_gain
from bvr.decomposer.remix_partition import partition


def test_each_fragment_needs_an_owner_even_when_it_is_quiet():
    rng = np.random.default_rng(3)
    a, b, quiet = rng.standard_normal((3, 16000)).astype("float32")
    quiet *= 0.07
    old = np.stack([a, b, quiet])
    assert partition(old, np.stack([b, a + quiet])) == (0, 1, 0)
    # Both partitions still score well on the two loud voices. Neither
    # independent estimate contains the quiet word, so there is no owner.
    assert partition(old, np.stack([b, a])) is None


def test_remixes_must_follow_the_changed_voice_in_every_phrase():
    rate = 16000
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((2, rate * 8)).astype("float32")
    quiet = np.zeros_like(a)
    raw = np.stack([quiet, b, a])
    both = np.stack([a, b])

    class Witness:
        def __init__(self, miss_word):
            self.miss_word = miss_word

        def separate(self, mix):
            if np.allclose(mix, a + b + a):
                main = 2 * a
                if self.miss_word:
                    # The speaker's overall gain is close to correct; their
                    # response to the known perturbation loses this word.
                    main[15360:20480] = a[15360:20480]
                return np.stack([main, quiet, b])
            assert np.allclose(mix, a + b + b)
            return np.stack([a, 2 * b, quiet])

    assert follows_gain(a + b, both, raw, Witness(False), rate)
    assert not follows_gain(a + b, both, raw, Witness(True), rate)


def test_residual_spends_only_shared_uncontested_sound_inside_existing_clips():
    from bvr.decomposer.remix_residual import supported_residual

    rate = 16000
    t = np.arange(2 * rate) / rate
    tone = lambda f: np.sin(2 * np.pi * t * f).astype("float32")
    a, b = tone(700), tone(1700)
    own, disputed, other = (0.1 * tone(f) for f in (2800, 3900, 5100))
    mix = a + b + own + disputed + other
    # Both witnesses hear 'own' on a. One attributes 'disputed' to b;
    # neither attributes 'other' to either person. Keep b exactly intact.
    narrow = np.stack([a + own + disputed, b])
    full = np.stack([b + disputed, a + own, other])
    ys = supported_residual(
        mix, np.stack([a, b]), narrow, full, [[(0.5, 1.5)], []], rate, 5
    )
    assert np.array_equal(b, ys[1])
    change = ys[0] - a
    assert not np.any(change[: rate // 2]) and not np.any(change[3 * rate // 2 :])
    tile = slice(3 * rate // 4, 5 * rate // 4)
    gain = lambda s: change[tile] @ s[tile] / (s[tile] @ s[tile])
    assert gain(own) > 0.95 and max(abs(gain(s)) for s in (disputed, other)) < 0.03
