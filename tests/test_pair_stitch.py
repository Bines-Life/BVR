"""双路盲拼只使用合成波形，不加载分离器、声纹或 ASR 模型。"""

from __future__ import annotations

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from bvr.errors import BvrError, ModelError, PairSeparationError
from bvr.separation._pair_stitch import stitch_pair, window_starts

SIZE = 64000
STEP = 32000


def _pair(n=SIZE + STEP):
    # 两路独立且电平不同。首尾保留非零印记以发现错一采样和补零回卷。
    y = np.random.default_rng(641).uniform(-0.15, 0.15, (2, n)).astype("f")
    y[1] *= 0.25
    y[:, 0] = [0.1, -0.02]
    y[:, -1] = [-0.1, 0.03]
    return y


def _tones(n):
    t = np.arange(n) / 16000
    return np.array([0.12 * np.sin(2 * np.pi * hz * t) for hz in (250, 400)], "f")


def _windows(y):
    for i, at in enumerate(window_starts(y.shape[1])):
        audio = y[:, at : at + SIZE]
        z = np.pad(audio, ((0, 0), (0, SIZE - audio.shape[1])))
        yield at, z * (75, 0.5, 10)[i % 3]


@pytest.mark.parametrize(
    "n,expected",
    [
        (1, (0,)),
        (63999, (0,)),
        (64000, (0,)),
        (64001, (0, 1)),
        (95999, (0, 31999)),
        (96000, (0, 32000)),
        (96001, (0, 16000, 32001)),
        (121969, (0, 28984, 57969)),
    ],
)
def test_window_clock(n, expected):
    assert window_starts(np.int64(n)) == expected


def test_long_clock_keeps_exact_integer_end():
    n = 2**31 + 917
    starts = window_starts(n)
    assert starts[0] == 0 and starts[-1] + SIZE == n
    assert np.all((np.diff(starts) > 0) & (np.diff(starts) <= STEP))


@pytest.mark.parametrize(
    "n", [True, np.bool_(True), 0, -1, 50.5, 10**90, np.timedelta64(3, "ns")]
)
def test_invalid_lengths(n):
    with pytest.raises(PairSeparationError):
        window_starts(n)


@pytest.mark.parametrize(
    "n", [5120, 15999, 63999, SIZE, SIZE + 1, 95999, 96000, 96001, 196000]
)
def test_common_calibration_and_anonymous_slots_with_reused_buffer(n):
    y = _pair(n)
    x = y.sum(axis=0)
    x.setflags(write=False)
    buffer = np.empty((2, SIZE * 2), dtype=">f4")[:, ::-2]

    def windows():
        for i, (at, z) in enumerate(_windows(y)):
            buffer[:] = z[::-1] if i % 2 else z
            buffer[:, n:] = 1e30  # 只有真实样本可以左右校准
            value = buffer.view()
            value.setflags(write=False)
            yield at, value

    a, b = stitch_pair(x, windows())
    assert a.shape == b.shape == (n,) and a.dtype == b.dtype == np.float32
    assert not np.shares_memory(a, b) and not np.shares_memory(a, x)
    assert not np.shares_memory(a, buffer)
    np.testing.assert_allclose([a, b], y, atol=2e-8)
    np.testing.assert_allclose(a + b, x, atol=3e-8)
    np.testing.assert_array_equal(x, y.sum(axis=0))


def test_one_continuing_waveform_is_enough_to_align():
    y = _pair()
    y[0, STEP:SIZE] = 0.0
    windows = [(at, v if at else v[::-1]) for at, v in _windows(y)]
    result = stitch_pair(y.sum(axis=0), windows)
    np.testing.assert_allclose(result, y[::-1], atol=2e-8)


@pytest.mark.parametrize("n", [0, 1, 399, 5119])
def test_short_input_never_consumes_windows(n):
    def invalid():
        raise AssertionError("不应读取模型")
        yield

    with pytest.raises(PairSeparationError):
        stitch_pair(np.ones(n, "f"), invalid())


@pytest.mark.parametrize("value", [0.0, 0.1, 1.1, np.nan, np.inf])
def test_bad_input_rejected_before_iteration(value):
    x = _pair(SIZE)[0]
    if value in (0.0, 0.1):
        x.fill(value)
    else:
        x[0] = value
    with pytest.raises(PairSeparationError):
        stitch_pair(x, iter(()))


@pytest.mark.parametrize(
    "kind", ["one", "same", "dc", "spike", "quiet", "cancel", "tiny", "pulse-train"]
)
def test_reject_insufficient_independent_signal(kind):
    y = _pair()
    if kind == "one":
        y[1] = 0
    elif kind == "same":
        y[1] = y[0] * 0.2
    elif kind == "dc":
        y[1] = 0.025
    elif kind == "spike":
        y[1] = 0
        y[1, -1] = 0.5
    elif kind == "quiet":
        y[1] *= 0.01
    elif kind == "tiny":
        y *= 1e-15
    elif kind == "pulse-train":
        y[:] = 0
        y[0, ::640] = 0.1
        y[1, 320::640] = 0.1
    else:
        y[1] -= y[0] * 0.99
    with pytest.raises(PairSeparationError):
        stitch_pair(y.sum(axis=0), _windows(y))


@pytest.mark.parametrize("kind", ["silence", "dc", "faint", "brief", "duplicate"])
def test_no_blind_assignment_when_overlap_is_uninformative(kind):
    y = _pair()
    common = y[:, STEP:SIZE]
    if kind == "silence":
        common[:] = 0
    elif kind == "dc":
        common[:] = 0.005
    elif kind == "faint":
        common *= 0.005
    elif kind == "brief":
        common[:, 4480:] = 0.0
    else:
        common[1] = common[0]
    windows = [(at, z[::-1] if at else z) for at, z in _windows(y)]
    with pytest.raises(PairSeparationError, match="共同信号"):
        stitch_pair(y.sum(axis=0), windows)


@pytest.mark.parametrize("offset", [0, 160, 378, STEP // 2, STEP - 640])
def test_short_role_swap_vetoes_correct_whole_window(offset):
    y = _pair()
    windows = list(_windows(y))
    z = windows[-1][1]
    z[:, offset : offset + 640] = z[::-1, offset : offset + 640]
    with pytest.raises(PairSeparationError, match="相互矛盾"):
        stitch_pair(y.sum(axis=0), windows)


@pytest.mark.parametrize("at", [0, SIZE // 2, SIZE - 640])
def test_missing_real_samples_or_local_cancellation(at):
    y = _pair(SIZE)
    for mode in ("blank", "cancel"):
        z = y.copy()
        fragment = z[:, at : at + 640]
        if mode == "blank":
            fragment[:] = 0.0
        else:
            fragment[0] += 0.30 * np.tile([1, -1], 320)
            fragment[1] -= 0.30 * np.tile([1, -1], 320)
        with pytest.raises(PairSeparationError, match="局部"):
            stitch_pair(y.sum(axis=0), [(0, z)])


@pytest.mark.parametrize("gain", [0, -1, -75, 1e-20])
def test_invalid_common_gain(gain):
    y = _pair(SIZE)
    with pytest.raises(PairSeparationError):
        stitch_pair(y.sum(axis=0), [(0, gain * y)])


def test_reject_overshoot_without_clipping_or_silent_rescaling():
    y = _pair(SIZE)
    y[:, 1] = [1.1, -0.25]
    with pytest.raises(PairSeparationError, match="幅度"):
        stitch_pair(y.sum(axis=0), [(0, y)])


def test_reject_missing_duplicate_excess_or_malformed_windows():
    y = _pair()
    x = y.sum(axis=0)
    first, second = list(_windows(y))
    bad = [[], [first], [first, first], [second, first], [first, second, ()]]
    bad.extend([[(at, first[1]), second] for at in [False, np.bool_(False), 0.0, 1]])
    for item in bad:
        with pytest.raises(PairSeparationError):
            stitch_pair(x, iter(item))


def test_reject_malformed_estimates_including_padding():
    y = _pair(15999)
    z = next(_windows(y))[1]
    for raw in (z[0], z[:, :15999], z.T, z.astype(float), np.ma.array(z), None):
        with pytest.raises(PairSeparationError):
            stitch_pair(y.sum(axis=0), [(0, raw)])
    z[0, -1] = np.nan
    with pytest.raises(PairSeparationError):
        stitch_pair(y.sum(axis=0), [(0, z)])


def test_model_exception_preserved_after_first_window():
    y = _pair()
    problem = ModelError("session")

    def windows():
        yield next(_windows(y))
        raise problem

    assert issubclass(PairSeparationError, BvrError)
    with pytest.raises(ModelError) as exc:
        stitch_pair(y.sum(axis=0), windows())
    assert exc.value is problem


def test_dc_cancellation_cannot_be_hidden_by_centering():
    y = _pair(SIZE)
    fake = y.copy()
    fake[0] += 0.3
    fake[1] -= 0.3
    with pytest.raises(PairSeparationError, match="抵消"):
        stitch_pair(y.sum(axis=0), [(0, fake)])


def test_same_artifact_in_silent_overlap_cannot_be_an_anchor():
    y = _pair()
    y[1] *= 4
    y[:, STEP:SIZE] = 0
    x = y.sum(axis=0)
    y[0, STEP:SIZE] = np.tile([-0.011, 0.011], STEP // 2)
    with pytest.raises(PairSeparationError, match="共同信号"):
        stitch_pair(x, _windows(y))


def test_whole_silent_windows_only_allowed_at_edges():
    y = _pair(3 * SIZE)
    y[:, :SIZE] = 0
    y[:, -SIZE:] = 0
    np.testing.assert_allclose(stitch_pair(y.sum(axis=0), _windows(y)), y, atol=2e-8)
    shifted = np.roll(y, SIZE + STEP, axis=1)
    with pytest.raises(PairSeparationError):
        stitch_pair(shifted.sum(axis=0), _windows(shifted))


@pytest.mark.parametrize("at", [0, SIZE // 2, SIZE - 640])
@pytest.mark.parametrize("mode", ["loss", "cancel", "silent"])
def test_local_dc_must_not_disappear_when_frames_are_centered(at, mode):
    y = _pair(SIZE)
    y[1] *= 4
    section = y[:, at : at + 640]
    if mode == "silent":
        section[:] = 0
    x = y.sum(axis=0)
    if mode == "loss":
        section[0] += 0.2
    else:
        section[0] += 0.4
        section[1] -= 0.4
    with pytest.raises(PairSeparationError, match="局部"):
        stitch_pair(x, [(0, y)])


@pytest.mark.parametrize("tail", [1, 160, 319])
def test_partial_last_frame_is_never_extra_support(tail):
    y = _pair(SIZE + tail)
    y[1] *= 4
    y[1, 15 * 320 : SIZE] = 0
    # 第二声部只有完整 15 帧和不足一帧的尾声。
    with pytest.raises(PairSeparationError, match="足量"):
        stitch_pair(y.sum(axis=0), _windows(y))


@pytest.mark.parametrize("volume", [1e-5, 1e-7])
def test_quiet_but_active_pair_keeps_both_levels(volume):
    y = _pair(SIZE + 319) * volume
    result = stitch_pair(y.sum(axis=0), _windows(y))
    np.testing.assert_allclose(result, y, atol=2e-8 * volume)


@pytest.mark.parametrize("case", ["leak", "solo", "ambiguous", "inverted"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("at", [0, STEP - 640])
def test_strong_contradiction_is_not_hidden_by_a_competing_signal(case, reverse, at):
    y = _tones(SIZE + STEP)
    if case in ("solo", "inverted"):
        y[1, STEP:SIZE] = 0
    if case == "ambiguous":
        y[1, STEP + at : STEP + at + 640] = y[0, STEP + at : STEP + at + 640]
    a, b = y[:, :SIZE].copy(), y[:, STEP:].copy()
    section = b[:, at : at + 640]
    p, q = section.copy()
    if case == "inverted":
        section[0], section[1] = -0.75 * p, 1.75 * p
    elif case != "ambiguous":
        # 一路还留下原声的一部分，但主体已经转到了另一槽，合成信号仍正确。
        section[0], section[1] = q + 0.25 * p, 0.75 * p
    if reverse:
        b = b[::-1]
    np.testing.assert_allclose(b.sum(0), y[:, STEP:].sum(0), atol=3e-8)
    with pytest.raises(PairSeparationError, match="相互矛盾|反相"):
        stitch_pair(y.sum(axis=0), [(0, a), (STEP, b)])


@pytest.mark.parametrize("factory", [Mock, MagicMock])
def test_clock_requires_a_real_integer(factory):
    clock = factory(spec=int)
    with pytest.raises(PairSeparationError):
        window_starts(clock)
    y = _pair(SIZE + 1)
    with pytest.raises(PairSeparationError):
        stitch_pair(y.sum(0), [(0, y[:, :SIZE]), (clock, y[:, 1:])])


@pytest.mark.parametrize("frames", [15, 16])
def test_a_competing_signal_never_counts_as_support(frames):
    y = _tones(SIZE + STEP)
    y[1, STEP:SIZE] = 0
    a, b = y[:, :SIZE].copy(), y[:, STEP:].copy()
    section = b[:, frames * 320 : STEP]
    section[1] = 0.25 * section[0]
    section[0] *= 0.75
    windows = [(0, a), (STEP, b)]
    x = y.sum(0)
    if frames == 15:
        with pytest.raises(PairSeparationError, match="共同信号"):
            stitch_pair(x, windows)
    else:
        first, second = stitch_pair(x, windows)
        np.testing.assert_allclose(first + second, x, atol=3e-8)
        np.testing.assert_allclose(
            [first[SIZE:], second[SIZE:]], y[:, SIZE:], atol=2e-8
        )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("mode", ["cross", "polarity", "majority", "silence"])
def test_loud_transfer_can_be_mixed_into_a_different_active_lane(mode, first, reverse):
    y = _tones(SIZE + STEP)
    start = 0 if first else STEP - 8000
    region = slice(STEP + start, STEP + start + 8000)
    p, q = y[:, region].copy()
    if mode == "silence":
        y[:, region] = 0
    a, b = y[:, :SIZE].copy(), y[:, STEP:].copy()
    dst = a[:, region] if first else b[:, start : start + 8000]
    if mode == "cross":
        dst[0], dst[1] = q + 0.55 * p, 0.45 * p
    elif mode == "polarity":
        dst[0], dst[1] = q - 1.01 * p, 2.01 * p
    elif mode == "majority":
        dst[0], dst[1] = 0.55 * p + 0.75 * q, 0.45 * p + 0.25 * q
    else:
        dst[0], dst[1] = 0.55 * p, -0.55 * p
    np.testing.assert_allclose(dst.sum(0), y[:, region].sum(0), atol=4e-8)
    with pytest.raises(PairSeparationError):
        stitch_pair(y.sum(0), [(0, a), (STEP, b[::-1] if reverse else b)])


@pytest.mark.parametrize("gain", [0.085, 0.20, 0.35])
def test_silence_cannot_prove_a_second_lane(gain):
    x, tone = _tones(SIZE)
    x[16000:] = 0
    result = np.stack([x, np.zeros_like(x)])
    result[0, 16000:] = gain * tone[16000:]
    result[1, 16000:] = -result[0, 16000:]
    np.testing.assert_array_equal(result.sum(0), x)
    with pytest.raises(PairSeparationError):
        stitch_pair(x, [(0, result)])


def test_fake_tuple_is_not_a_window():
    with pytest.raises(PairSeparationError):
        stitch_pair(_pair(SIZE)[0], [Mock(spec=tuple)])


@pytest.mark.parametrize("leak", [0.20, 0.35, 0.45])
@pytest.mark.parametrize("first", [False, True])
def test_an_existing_weaker_copy_cannot_hide_new_transfer(leak, first):
    y = _tones(SIZE + STEP)
    p, q = y[:, STEP:SIZE]
    a, b = y[:, :SIZE].copy(), y[:, STEP:].copy()
    left, right = a[:, STEP:], b[:, :STEP]
    old, changed = (left, right) if first else (right, left)
    old[0, -8000:] += leak * q[-8000:]
    old[1, -8000:] *= 1 - leak
    changed[0, -8000:] = (q + 0.55 * p)[-8000:]
    changed[1, -8000:] = 0.45 * p[-8000:]
    with pytest.raises(PairSeparationError):
        stitch_pair(y.sum(0), [(0, a), (STEP, b)])


@pytest.mark.parametrize("leak", [0.52, 0.80, 1.20])
@pytest.mark.parametrize("length,shift", [(640, 97), (4800, 0), (22400, 0)])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_opposing_leakage_cannot_hide_a_transfer(leak, length, shift, first, reverse):
    y = _tones(SIZE + STEP)
    y[0] /= 3
    end = STEP + length + shift if first else SIZE - shift
    region = slice(end - length, end)
    y[1, region] -= leak * y[0, region]
    if reverse:
        y = y[::-1]
    x = y.sum(0)
    a, b = y[:, :SIZE].copy(), y[:, STEP:].copy()
    # 仅另一槽原本有反向串音时，两个一致的估计仍应正常拼接。
    np.testing.assert_allclose(stitch_pair(x, [(0, a), (STEP, b)]), y, atol=2e-8)
    section = a[:, region] if first else b[:, end - length - STEP : end - STEP]
    src, dest = section[::-1] if reverse else section
    # 弱路整个移入对方，新增波形带有额外杂音，回混仍与原音一致。
    delta = src + 0.007 * np.sin(2 * np.pi * 650 * np.arange(length) / 16000)
    dest += delta
    src -= delta
    np.testing.assert_allclose(src + dest, x[region], atol=3e-8)
    with pytest.raises(PairSeparationError, match="转移"):
        stitch_pair(x, [(0, a), (STEP, b)])


@pytest.mark.parametrize(
    "duration,share,artifact,peak",
    [(32000, 0.5, 0.05, 6), (32000, 0.5, 0.071, 6), (5120, 0.11, 0.006, 1)],
)
def test_cancellation_in_silence_cannot_hide_duplicated_speech(
    duration, share, artifact, peak
):
    x, z = _tones(SIZE)
    x[:320] *= peak
    x[duration:] = 0
    z[:duration] = 0
    z *= artifact / 0.12
    # 有声区完全重复，静音处的反相估计会降低全局相关。
    y = np.stack([share * x + z, (1 - share) * x - z])
    np.testing.assert_allclose(y.sum(0), x, atol=2e-8)
    assert abs(np.corrcoef(y)[0, 1]) < 0.40
    with pytest.raises(PairSeparationError, match="过于相似"):
        stitch_pair(x, [(0, y)])
