"""自动语音窗口的双电平周期脉冲判据。"""

import numpy as np
import pytest

from bvr.asr.service import _regular_pulses


def _samples(*, periods=(1600, 1600, 1600), widths=(2, 2, 2, 2), length=6400):
    x = np.zeros(length, dtype=np.float32)
    for onset, width in zip(np.cumsum((1, *periods)), widths, strict=True):
        x[onset : onset + width] = 0.25
    return x


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, True),
        ({"widths": (1, 2, 1, 2), "periods": (1600, 1601, 1600)}, True),
        ({"widths": (2, 3, 3, 4)}, False),
        ({"periods": (1599, 1600, 1601)}, False),
        ({"widths": (32,) * 4}, True),
        ({"widths": (33,) * 4, "length": 6600}, False),
        ({"widths": (32,) * 4, "length": 6399}, False),
        ({"periods": (322,) * 3}, True),
        ({"periods": (321,) * 3}, False),
        ({"periods": (1600,) * 2, "widths": (2,) * 3}, False),
        ({"periods": (1200,) * 4, "widths": (2,) * 5}, True),
    ],
)
def test_pulses_require_consistent_period_width_gap_and_duty_cycle(options, expected):
    assert _regular_pulses(_samples(**options)) is expected


@pytest.mark.parametrize("baseline", [0, -0.125, 1 / 32768])
@pytest.mark.parametrize("sign", [-1, 1])
def test_pulses_require_exactly_two_levels_and_complete_edges(baseline, sign):
    x = baseline + sign * _samples()
    assert _regular_pulses(x)
    for i in (0, 1, 2, 3, 801, 4802, -1):
        changed = x.copy()
        changed[i] = np.nextafter(changed[i], np.float32(1))
        assert not _regular_pulses(changed)
    for truncated in (x[1:], x[:4803], x[:0], np.full_like(x, baseline)):
        assert not _regular_pulses(truncated)
    x[1:3] = baseline - sign * 0.25
    assert not _regular_pulses(x)


@pytest.mark.parametrize("level", [0, 0.25])
def test_bad_samples_are_not_pulses(level):
    x = _samples()
    x[x == level] = np.inf
    assert not _regular_pulses(x)
