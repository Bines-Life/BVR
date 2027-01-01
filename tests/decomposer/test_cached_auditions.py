"""复核已接受结果时，成对试听和三人子集均只读现有缓存。"""

from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr.decomposer.pair_audition import pair_auditions
from bvr.decomposer.peel_coverage import _explains_guides, retains_guides
from bvr.separation.wideband import WidebandSeparator

RATE = 16000


def _sources(count):
    t = np.arange(RATE + 1) / RATE
    return np.asarray(
        [0.05 * np.sin(2 * np.pi * (192 + i * 160) * t) for i in range(count)],
        dtype="f",
    )


def _responses(y):
    # 模拟真实接口，第二次试听的顺序和半句都要掉换。
    gap = np.zeros(round(0.075 * RATE), dtype="f")
    cut = y.shape[1] // 2
    for i, j in combinations(range(len(y)), 2):
        for left, right, cue, tail in (
            (i, j, slice(None, cut), slice(cut, None)),
            (j, i, slice(cut, None), slice(None, cut)),
        ):
            a, b = y[left, cue], y[right, cue]
            zero = np.zeros_like(a)
            response = np.stack(
                [
                    np.concatenate((a, gap, zero, gap, y[left, tail])),
                    np.concatenate((zero, gap, b, gap, y[right, tail])),
                ]
            )
            yield response[::-1]


@pytest.mark.parametrize("count", [4, 5])
@pytest.mark.parametrize("cached", [False, True])
def test_both_halves_of_every_pair_follow_one_policy(count, cached):
    y = _sources(count)
    sep = Mock()
    selected = sep.separate_cached if cached else sep.separate
    selected.side_effect = _responses(y)
    heard = pair_auditions(y.sum(0), y, sep, RATE, local_only=cached)
    np.testing.assert_array_equal(heard, np.repeat(y[:, None], count - 1, axis=1))
    assert selected.call_count == count * (count - 1)
    (sep.separate if cached else sep.separate_cached).assert_not_called()


@pytest.mark.parametrize("index", [0, 9, 19])
@pytest.mark.parametrize(
    "bad", ["missing", "shape", "masked", "int", "nan", "inf", "overflow", "zero"]
)
def test_unusable_pair_observation_never_retries_online(bad, index):
    y = _sources(5)
    responses = list(_responses(y))
    row = responses[index]
    responses[index] = {
        "missing": None,
        "shape": row[:, :-1],
        "masked": np.ma.array(row, mask=False),
        "int": (row * 32768).astype("i2"),
        "nan": np.full_like(row, np.nan),
        "inf": np.full_like(row, np.inf),
        "overflow": row * np.finfo(row.dtype).max,
        "zero": np.zeros_like(row),
    }[bad]
    sep = Mock()
    sep.separate_cached.side_effect = responses
    assert pair_auditions(y.sum(0), y, sep, RATE, local_only=True) is None
    assert sep.separate_cached.call_count == index + 1
    sep.separate.assert_not_called()


def test_masked_or_invalid_cues_fall_back_before_inference():
    y = _sources(4)
    x = y.sum(0)
    sep = Mock()
    for mix, sources in (
        (np.ma.array(x, mask=True), y),
        (x, np.ma.array(y, mask=False)),
        (x, np.full_like(y, np.nan)),
        (x, y[:, 1:]),
        (x[:-1], y),
        (x, y[:1]),
        (np.zeros_like(x), y),
        (x, np.ones_like(y)),
    ):
        assert pair_auditions(mix, sources, sep, RATE, local_only=True) is None
    assert not sep.mock_calls


@pytest.mark.parametrize("damaged", [False, True])
def test_missing_pair_weights_do_not_change_download_policy(
    tmp_path, monkeypatch, damaged
):
    y = _sources(5)
    sep = WidebandSeparator(tmp_path, download=True, sources=2)
    if damaged:
        file = tmp_path / sep.asset.filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"broken")
    download = Mock(side_effect=AssertionError)
    monkeypatch.setattr("bvr.separation.wideband.wideband_checkpoint", download)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert pair_auditions(y.sum(0), y, sep, RATE, local_only=True) is None
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert not sep._attempted
    download.assert_not_called()


def test_legacy_four_way_partitions_include_every_held_out_voice():
    y = _sources(4)
    guides = [SimpleNamespace(audio=s, origins=()) for s in y]
    mix = y.sum(0)
    heard = np.repeat(y[:, None], 3, axis=1)
    assert retains_guides(mix, guides, y, heard, RATE)
    assert _explains_guides(mix, guides, [mix] * 4, RATE)
    for i in range(4):
        for j in range(3):
            missing = heard.copy()
            missing[i, j] = 0
            assert not retains_guides(mix, guides, y, missing, RATE)
        assert not _explains_guides(mix, guides, [mix, mix - y[i]], RATE)


def test_every_complementary_reconstruction_must_explain_all_guides():
    y = _sources(5)
    mix = y.sum(0)
    guides = [
        SimpleNamespace(audio=s, origins=()) for s in (y[0], y[1] + y[3], y[2] + y[4])
    ]
    reconstructions = [mix] * 11
    assert _explains_guides(mix, guides, reconstructions, RATE)
    for i in range(len(reconstructions)):
        damaged = reconstructions.copy()
        damaged[i] = mix - y[i % 5]
        assert not _explains_guides(mix, guides, damaged, RATE)
    for invalid in (
        [],
        [mix, mix[:-1]],
        [np.ma.array(mix, mask=True)],
        [np.full_like(mix, np.nan)],
    ):
        assert not _explains_guides(mix, guides, invalid, RATE)
