"""Speaker count must not be inferred from the number of returned output slots."""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.pair_audition import _response
from bvr.decomposer.peel_coverage import high_peels, retains_guides


def test_held_out_waveform_cannot_choose_its_own_permutation():
    rate = 16000
    rng = np.random.default_rng(35)
    a, b, c, d = rng.normal(size=(4, rate)).astype("float32")
    gap = 160
    zeros = np.zeros_like(a)
    pause = np.zeros(gap, dtype="float32")

    def model(first, second):
        return np.stack(
            [
                np.concatenate((a, pause, zeros, pause, first)),
                np.concatenate((zeros, pause, b, pause, second)),
            ]
        )

    targets = np.stack((c, d))
    # The model may choose either ordering, but its two cue slots must keep
    # their owners on the disjoint test half.
    assert np.array_equal(
        _response(model(c, d)[::-1], a, b, gap, c + d, targets, rate), targets
    )
    assert _response(model(d, c), a, b, gap, c + d, targets, rate) is None
    slipped = c.copy()
    slipped[: rate // 3] = d[: rate // 3]
    assert _response(model(slipped, d), a, b, gap, c + d, targets, rate) is None


def test_a_real_extra_voice_in_the_peeled_high_band_is_not_accounted_for_by_silence():
    rate = 16000
    t = np.arange(2 * rate) / rate

    def tone(hz):
        return np.sin(2 * np.pi * hz * t).astype("float32")

    src = np.stack([tone(f) for f in (160, 340, 580, 730)])
    extra = 0.1 * tone(5300)
    guides = [
        SimpleNamespace(audio=z, origins=("sepformer:sepformer_3mix",)) for z in src[:3]
    ]
    guides.extend(
        SimpleNamespace(audio=z, origins=("voxlock:blind_peel",))
        for z in [extra, 0.3 * extra]
    )
    views = np.repeat(src[:, None], 3, axis=1)
    assert high_peels(guides, rate)
    assert not retains_guides(src.sum(0) + extra, guides, src, views, rate)
    guides[-1] = SimpleNamespace(audio=tone(480), origins=("voxlock:blind_peel",))
    assert not high_peels(guides, rate)


def test_reduction_checks_upper_band_even_when_full_waveforms_and_mix_agree():
    from bvr.decomposer.peel_coverage import _upper_band_agrees

    rate = 16000
    t = np.arange(rate) / rate
    src = np.sin(2 * np.pi * np.array([211, 310, 405, 520])[:, None] * t)
    src += 0.025 * np.sin(2 * np.pi * np.arange(4500, 4900, 100)[:, None] * t)
    views = np.repeat(src[:, None], 3, axis=1)
    assert _upper_band_agrees(src, views, rate)
    # Every waveform still correlates above .99 and every pair sums exactly,
    # but one independently decoded pair gives the fifth voice to its rival.
    fifth = 0.07 * np.sin(2 * np.pi * 6050 * t)
    src[0] += fifth
    views[0] += fifth
    views[0, 0] -= fifth
    views[1, 0] += fifth
    assert np.corrcoef(src[0], views[0, 0])[0, 1] > 0.99
    assert not _upper_band_agrees(src, views, rate)
