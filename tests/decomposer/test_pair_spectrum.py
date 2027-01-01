"""双模型的增量互证必须在同一说话人和同一时频位置成立。"""

import numpy as np
import pytest

from bvr.decomposer.pair_spectrum import _supported_delta, _witness
from bvr.decomposer.residual_witness import explains_mixture, unexplained_regions

RATE = 16000


@pytest.fixture
def pair():
    return np.random.default_rng(214).normal(0, 0.05, (2, RATE * 2 + 77)).astype("f")


def test_two_anchors_are_positive_distinct_and_independent_of_slot_order(pair):
    x = pair.sum(axis=0)
    clean = pair.copy()
    clean.setflags(write=False)
    assert np.array_equal(_witness(x, pair, clean[::-1], 2), pair)
    third = np.random.default_rng(945).normal(0, 0.001, x.shape).astype("f")
    view = np.stack((clean[1], third, clean[0]))
    witness = _witness(x, pair, view, 3)
    np.testing.assert_array_equal(witness[:2], pair)
    np.testing.assert_array_equal(witness[2], third)
    # 原轨若都只对应同一声部，不能把它们当作独立发言。
    assert _witness(x, np.stack((pair[0], pair[0])), view, 3) is None
    assert _witness(x, pair * np.array([[1], [-1]]), view, 3) is None
    shared = pair.copy()
    shared[0] += 0.35 * shared[1]
    assert _witness(x, shared, view, 3) is None
    assert _witness(x, pair, 0.8 * pair, 2) is None
    # 允许余量很小的第三槽，但相加正确本身不能证明只有两位。
    rival = np.stack((clean[0] * 0.7, clean[0] * 0.3, clean[1]))
    assert _witness(x, pair, rival, 3) is None


def test_malformed_and_missing_witnesses_fail_closed(pair):
    x = pair.sum(axis=0)
    for z in (
        None,
        np.ma.array(pair),
        pair.T,
        pair[:1],
        pair[:, :-1],
        pair.astype(int),
        np.full_like(pair, np.nan),
        np.full_like(pair, np.inf),
    ):
        assert _witness(x, pair, z, 2) is None


def test_recovery_does_not_forge_a_word_or_suppress_an_existing_one(pair):
    silent = np.zeros_like(pair)
    extra = np.zeros_like(pair[:1])
    triple = np.vstack([pair, extra])
    # 同时验证不足 128 个采样点的尾帧、非连续数组和只读输入。
    reversed_pair = pair[:, ::-1]
    reversed_pair.setflags(write=False)
    delta = _supported_delta(silent, reversed_pair, reversed_pair, triple[:, ::-1])
    np.testing.assert_allclose(delta, reversed_pair, atol=1e-6)
    assert not np.any(_supported_delta(pair, silent, silent, np.zeros_like(triple)))
    # 两个模型分别都能独立说“不”。
    assert not np.any(_supported_delta(silent, pair, silent, triple))
    assert not np.any(_supported_delta(silent, pair, pair, np.zeros_like(triple)))
    # 缩小已有的正相语句不能得到任何补偿量。
    assert not np.any(_supported_delta(pair, pair * 0.5, pair * 0.5, triple * 0.5))


def test_short_unassigned_voice_can_veto_its_own_time_frequency_bins(pair):
    pulse = np.zeros_like(pair)
    pulse[0, 17000:20200] = pair[0, 17000:20200]
    third = np.vstack([pulse, pulse[:1]])
    # 一位只插话 200ms 的人，即使总功率不大，局部足以否决。
    active = _supported_delta(np.zeros_like(pulse), pulse, pulse, third)
    assert not np.any(active)
    # 低于局部 5% 振幅才不折减。独立候选停顿之外不能出现反变换尾巴。
    third[2] *= 0.025
    active = _supported_delta(np.zeros_like(pulse), pulse, pulse, third)
    np.testing.assert_allclose(active, pulse, atol=1e-6)
    assert not np.any(active[pulse == 0])
    third[2] *= 3
    active = _supported_delta(np.zeros_like(pulse), pulse, pulse, third)
    assert 0.48 < np.linalg.norm(active) / np.linalg.norm(pulse) < 0.52


def test_repair_and_final_judgment_apply_the_same_local_power_limit(pair):
    x = pair.sum(axis=0)
    assert not unexplained_regions(x, np.zeros_like(x), RATE)
    for region in (slice(0, 5120), slice(15360, 20480), slice(30720, None)):
        residual = np.zeros_like(x)
        residual[region] = 0.4 * x[region]
        [(lo, hi)] = unexplained_regions(x, residual, RATE)
        assert 0 <= lo <= region.start / RATE
        assert (region.stop or len(x)) / RATE <= hi <= len(x) / RATE
        assert not explains_mixture(x, (x - residual)[None, :], RATE)
    # 整体不合格但每帧都未超标，不能把整段当作可替换的窗口。
    assert not explains_mixture(x, (0.75 * x)[None, :], RATE)
    assert not unexplained_regions(x, 0.25 * x, RATE)
