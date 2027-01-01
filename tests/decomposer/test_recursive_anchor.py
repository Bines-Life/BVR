"""Five-source recursion must not consume a pair because of a cosine tie."""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer import recursive_four as recursive

RATE = 16_000


@pytest.mark.parametrize("volume", [0.05, 0.05001, 0.05 * (17 / 30)])
@pytest.mark.parametrize("local", [False, True])
def test_five_sources_keep_a_single_guide_at_different_levels(volume, local):
    t = np.arange(2 * RATE) / RATE
    tones = np.array(
        [volume * np.sin(2 * np.pi * f * t) for f in range(200, 700, 100)],
        dtype=np.float32,
    )
    calls = []

    def estimate(wave):
        i, j, *rest = np.flatnonzero(tones @ wave > 1)
        return np.stack((tones[i], tones[j], tones[rest].sum(axis=0)))

    def wide(wave):
        calls.append(len(np.flatnonzero(tones @ wave > 1)))
        return estimate(wave)

    # The final estimate before removing the second anchor is the sum of
    # two sources. Its self-correlation ties the pure guides in both views.
    options = {"separate_cached" if local else "separate": wide}
    output = recursive.recursive_images(
        tones.sum(axis=0),
        tones[:3],
        SimpleNamespace(**options),
        SimpleNamespace(separate=lambda x: tuple(estimate(x))),
        RATE,
        count=5,
        local_only=local,
    )
    assert calls[:3] == [5, 4, 3]
    assert output is not None
    # A complete reconstruction alone could also include a silent fifth track.
    order = np.argmax(output @ tones.T, axis=1)
    assert sorted(order) == list(range(5))
    np.testing.assert_allclose(output, tones[order], atol=1e-6)


@pytest.mark.parametrize(
    "scores, minimum, selected",
    [
        ([1.0 - 1e-13, 1.0 + 1e-13], 0.85, 0),
        ([0.8499999999999, 0.85], 0.85, 1),
        ([0.8499999999999, 0.83], 0.85, None),
        ([0.80, 0.77], 0.80, 0),
        ([0.80, 0.77], 0.85, None),
        ([0.95, 0.95 + 1e-9], 0.85, 1),
        ([0.93, np.nan], 0.85, None),
        ([np.inf, 0.89], 0.85, None),
    ],
)
def test_tie_break_never_promotes_a_below_threshold_guide(scores, minimum, selected):
    assert recursive._anchor_slot(np.array(scores), minimum) == selected
