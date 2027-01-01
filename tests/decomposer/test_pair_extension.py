"""局部修复不能用整段平均值掩盖边界缺词，也不能覆盖另一个选区。"""

from dataclasses import replace

import numpy as np
import pytest

from bvr.decomposer.pair_extension import single_extension, verified_partial
from bvr.decomposer.types import _SpeechCandidate

RATE = 16_000


@pytest.mark.parametrize("case", ["bridge", "new_sentence", "both", "none"])
def test_only_one_attached_phrase_can_be_extended(case):
    wave = np.ones(RATE * 3, dtype="f")
    old = _SpeechCandidate(
        wave, ((0.4, 1, 0.9), (1.5, 2, 0.9)), np.eye(2)[0], 0.9, ("test",)
    )
    spans = {
        "bridge": [(0.4, 2)],
        "new_sentence": [(0.4, 1), (1.5, 2), (2.5, 2.7)],
        "both": [(0.1, 1), (1.5, 2.3)],
        "none": [(0.4, 1), (1.5, 2)],
    }
    candidate = replace(old, clips=tuple((a, b, 0.9) for a, b in spans[case]))
    assert single_extension(old, candidate, wave, [(0, 3)], RATE, 15) is None


def test_any_offset_and_neighbors_must_pass_while_distant_samples_must_be_identical():
    x = np.ones(RATE * 6, dtype="f")
    a = np.zeros_like(x)
    a[19_200:21_000] = 0.9
    a[71_500:72_700] = 0.9  # 另一处原本就有缺口
    region = np.zeros(len(x), bool)
    region[19_200:21_000] = True
    b = a.copy()
    b[region] = 0
    assert verified_partial(x, a, b, region, RATE)
    for changed in (0, 71_500, -1):
        stale = b.copy()
        stale[changed] += 1e-5
        assert not verified_partial(x, a, stale, region, RATE)
    # 未申报但位于相邻窗内的原有错误，哪怕没有增加，也不能一同放过。
    a[24_800:25_500] = 0.9
    b[24_800:25_500] = 0.9
    assert not verified_partial(x, a, b, region, RATE)
    assert not verified_partial(x, b, b, np.zeros_like(region), RATE)
