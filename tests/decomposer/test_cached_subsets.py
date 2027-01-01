"""Only cached models and simultaneous evidence can challenge a valid trio."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr.decomposer.four_activity import supports_activity
from bvr.decomposer.recursive_four import recursive_images
from bvr.decomposer.types import _SpeechCandidate

RATE = 16_000


def _signals(n):
    t = np.arange(2 * RATE) / RATE
    return np.asarray(
        [0.05 * np.sin(2 * np.pi * f * t) for f in range(200, 200 + 100 * n, 100)],
        dtype="f",
    )


@pytest.mark.parametrize("count", [4, 5])
@pytest.mark.parametrize("local", [False, True])
def test_recursive_subsets_use_one_model_policy_throughout(count, local):
    signals = _signals(count)
    mix = signals.sum(0)

    def estimate(wave):
        i, j, *others = np.flatnonzero(signals @ wave > 1)
        return np.stack([signals[i], signals[j], signals[others].sum(0)])

    wide = Mock()
    run = wide.separate_cached if local else wide.separate
    run.side_effect = estimate
    narrow = Mock()
    narrow.separate.side_effect = lambda x: tuple(estimate(x))
    result = recursive_images(
        mix, signals[:3], wide, narrow, RATE, count=count, local_only=local
    )
    assert result is not None
    np.testing.assert_allclose(result.sum(0), mix, atol=1e-6)
    subsets = 4 if count == 4 else 10
    assert run.call_count == count - 2 + 4 * subsets
    assert narrow.separate.call_count == count - 3 + subsets
    (wide.separate if local else wide.separate_cached).assert_not_called()

    # 每个实际推理前都有回调，包括逐个排除的子集。四轮合并与末轮复核也报告忙碌。
    calls = []
    wide.reset_mock()
    narrow.reset_mock()
    observed = recursive_images(
        mix,
        signals[:3],
        wide,
        narrow,
        RATE,
        count=count,
        local_only=local,
        pulse=lambda detail: calls.append(run.call_count + narrow.separate.call_count),
    )
    np.testing.assert_array_equal(observed, result)
    total = run.call_count + narrow.separate.call_count
    assert len(calls) == total + 5
    assert set(calls) == set(range(total + 1))

    # 最后一次窄带复核前取消，不能再进入模型。
    wide.reset_mock()
    narrow.reset_mock()

    def stop(detail):
        if run.call_count + narrow.separate.call_count == total - 1:
            raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        recursive_images(
            mix,
            signals[:3],
            wide,
            narrow,
            RATE,
            count=count,
            local_only=local,
            pulse=stop,
        )
    assert run.call_count + narrow.separate.call_count == total - 1
    (wide.separate if local else wide.separate_cached).assert_not_called()


@pytest.mark.parametrize("count", [4, 5])
@pytest.mark.parametrize(
    "fault", ["none", "disjoint", "masked", "bad_clock", "bad_shape"]
)
def test_two_offsets_must_support_each_pair_at_the_same_time(count, fault):
    signals = _signals(count)
    mix = signals.sum(0)
    candidates = [
        _SpeechCandidate(y, ((0.0, 2.0, 0.95),), np.eye(count)[i], 0.95, ("test",))
        for i, y in enumerate(signals)
    ]

    def local_activity(inputs, offset):
        centers = np.arange(495, 160000, 270) - offset
        centers = centers[(centers >= 0) & (centers < len(mix))].astype(np.uint64)
        labels = np.zeros((len(inputs), len(centers), 3), dtype=bool)
        labels[:, :, 0] = True
        labels[0, :, 1] = labels[1 + count :, :, 1] = True
        if fault == "disjoint":
            labels[1 : count + 1, centers >= RATE if not offset else centers < RATE] = (
                False
            )
        if offset:
            if fault == "masked":
                labels = np.ma.array(labels, mask=False)
            if fault == "bad_clock":
                centers[0] += 1
            if fault == "bad_shape":
                labels = labels[:-1]
        return labels, centers, 270 / RATE

    e = SimpleNamespace(
        sample_rate=RATE, _diarizer=SimpleNamespace(local_activity=local_activity)
    )
    assert supports_activity(
        e, mix, candidates, check_embedding=False, strict=True
    ) is (fault == "none")


@pytest.mark.parametrize("source", ["wide", "narrow"])
@pytest.mark.parametrize("fault", ["masked", "truncated", "invalid", "missing"])
def test_unusable_cached_observations_reject_without_online_retry(source, fault):
    signals = _signals(4)
    wide = Mock()
    narrow = Mock()
    wide.separate_cached.return_value = signals[:3]
    narrow.separate.return_value = tuple(signals[:3])
    invalid = {
        "masked": np.ma.array(signals[:3], mask=False),
        "truncated": signals[:3, :-1],
        "invalid": np.full_like(signals[:3], np.nan),
        "missing": None,
    }[fault]
    if source == "wide":
        wide.separate_cached.return_value = invalid
    else:
        narrow.separate.return_value = invalid
    assert (
        recursive_images(
            signals.sum(0), signals[:3], wide, narrow, RATE, local_only=True
        )
        is None
    )
    wide.separate.assert_not_called()


@pytest.mark.parametrize("count", [4, 5])
@pytest.mark.parametrize("interval_ms", [90, 160, 240, 300])
@pytest.mark.parametrize(("floor", "dc"), [(0.0, 0.0), (-0.01, 0.0), (0.0, 0.005)])
def test_alternating_voices_cannot_validate_each_other_via_detector_tails(
    count, interval_ms, floor, dc
):
    signals = np.tile(_signals(count), (1, 2))
    samples = np.arange(signals.shape[1])
    state = (samples // (interval_ms * 16)) % 2
    for i in (0, 1):
        signals[i, state != i] *= floor
        signals[i] += dc if i == 0 else -dc
    candidates = [
        _SpeechCandidate(
            y, ((0.0, len(y) / RATE, 0.95),), np.eye(count)[j], 0.95, ("test",)
        )
        for j, y in enumerate(signals)
    ]

    def local_activity(inputs, offset):
        centers = np.arange(495, 160000, 270) - offset
        centers = centers[(centers >= 0) & (centers < len(samples))]
        labels = np.zeros((len(inputs), len(centers), 3), bool)
        labels[:, :, 0] = True
        labels[0, :, 1] = labels[count + 1 :, :, 1] = True
        positions = np.clip(
            centers[:, None] + np.arange(-480, 481), 0, len(samples) - 1
        )
        for i in (0, 1):
            labels[1 + i, :, 0] = (state[positions] == i).any(1)
        return labels, centers, 270 / RATE

    e = SimpleNamespace(
        sample_rate=RATE, _diarizer=SimpleNamespace(local_activity=local_activity)
    )
    assert supports_activity(e, signals.sum(0), candidates, check_embedding=False)
    assert not supports_activity(
        e, signals.sum(0), candidates, check_embedding=False, strict=True
    )


@pytest.mark.parametrize("fault", ["pair", "dc", "base", "absent"])
def test_no_inference_on_constant_or_absent_inputs(fault):
    signals = _signals(4)
    if fault == "pair":
        signals[1] = -signals[0]
    elif fault == "dc":
        signals[1] = 0.04
    mix = signals.sum(0)
    if fault == "base":
        mix[:] = 0.1
    candidates = [
        _SpeechCandidate(y, ((0.0, 2.0, 0.95),), np.eye(4)[j], 0.95, ("test",))
        for j, y in enumerate(signals)
    ]
    if fault == "absent":
        candidates[0] = None
    e = SimpleNamespace(sample_rate=RATE, _diarizer=Mock())
    e._diarizer.local_activity.return_value = None
    assert not supports_activity(e, mix, candidates, check_embedding=False, strict=True)
    e._diarizer.local_activity.assert_not_called()


@pytest.mark.parametrize("fault", ["short", "int", "bool", "nested", "masked", "rank"])
def test_reject_mixed_narrow_rows_before_dtype_promotion(fault):
    from bvr.decomposer.recursive_four import _narrow

    a, b, c = _signals(3)
    bad = {
        "short": c[:-1],
        "int": np.sign(c).astype(int),
        "bool": c > 0,
        "nested": c.tolist(),
        "masked": np.ma.array(c),
        "rank": c[:, None],
    }[fault]
    sep = SimpleNamespace(separate=lambda _: (a, b, bad))
    assert _narrow(sep, a + b + c, strict=True) is None


def test_duration_does_not_fill_gaps_or_reuse_a_pulse():
    from bvr.decomposer.four_activity import _simultaneous_samples

    # Three 10 ms windows and a partial tail. Ignore the first and last
    # samples outside the shared region and the weak or silent samples.
    a = np.ones(511)
    b = a.copy()
    b[160:320] = 1e-6
    b[238:240] = 10.0
    b[320:480:2] = 0
    shared = np.ones(511, dtype=bool)
    shared[:12] = False
    shared[-1] = False
    assert _simultaneous_samples(a, b, shared, RATE) == 148 + 2 + 80 + 30
