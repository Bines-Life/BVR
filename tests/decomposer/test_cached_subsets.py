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
