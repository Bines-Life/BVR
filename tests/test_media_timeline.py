"""媒体默认音轨的采样时钟。避免把静音空洞压缩成连续发言。"""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from bvr import media_decode
from bvr.audio import load_audio, load_master_audio
from bvr.errors import AudioLoadError


def _write_track(
    path: Path,
    stamps: list[int],
    *,
    rate: int = 16000,
    count: int | list[int] = 1600,
    codec: str = "pcm_s16le",
    stereo: bool = False,
):
    with av.open(str(path), "w") as container:
        output = container.add_stream(codec, rate=rate)
        output.layout = "stereo" if stereo else "mono"
        for i, stamp in enumerate(stamps):
            length = count[i] if isinstance(count, list) else count
            mono = np.full(length, 4000 + i, dtype="int16")
            data = (
                np.stack([mono, -mono], axis=-1).reshape(1, -1)
                if stereo
                else mono[None, :]
            )
            frame = av.AudioFrame.from_ndarray(
                data, format="s16", layout=output.layout.name
            )
            frame.sample_rate = rate
            frame.time_base = Fraction(1, rate)
            frame.pts = stamp
            for packet in output.encode(frame):
                container.mux(packet)
        for packet in output.encode():
            container.mux(packet)


@pytest.mark.parametrize("shift", [0, 8000, 1600000])
@pytest.mark.parametrize("stereo", [False, True])
def test_real_gaps_keep_speech_positions_and_channels(tmp_path, shift, stereo):
    path = tmp_path / "meeting.mkv"
    offsets = [0, 1600, 24000, 25600, 32000]
    _write_track(path, [s + shift for s in offsets], stereo=stereo)
    expected = np.zeros(33600, dtype=np.float32)
    for i, offset in enumerate(offsets):
        expected[offset : offset + 1600] = (4000 + i) / 32768
    for source in (path, path.read_bytes()):
        master = load_master_audio(source)
        assert master.sample_rate == 16000
        assert master.channels == (2 if stereo else 1)
        assert master.inverted_stereo is stereo
        np.testing.assert_array_equal(master.samples[:, 0], expected)
        if stereo:
            np.testing.assert_array_equal(master.samples[:, 1], -expected)
        np.testing.assert_array_equal(load_audio(source).samples, expected)


@pytest.mark.parametrize(
    ("extension", "codec", "rate", "count", "jitter"),
    [
        ("m4a", "aac", 16000, 1024, 0),
        ("mkv", "aac", 44100, 1024, 45),
        ("webm", "libopus", 48000, 960, 48),
        ("ts", "aac", 48000, 1024, 0),
    ],
)
def test_timing_relative_to_actual_decoded_frames(
    tmp_path, extension, codec, rate, count, jitter
):
    # 保留编解码器自己的起音和尾部行为，不把起始 PTS 或容器总时长填入母带。
    path = tmp_path / f"gap.{extension}"
    stamps = [i * count + rate // 2 for i in range(20)]
    for gap in (0, round(rate * 1.3)):
        _write_track(
            path,
            [v if i < 10 else v + gap for i, v in enumerate(stamps)],
            codec=codec,
            rate=rate,
            count=count,
        )
        with av.open(str(path)) as f:
            decoded = sum(frame.samples for frame in f.decode(audio=0))
        y, sr = media_decode.decode_media(path)
        assert sr == rate
        assert abs(len(y) - decoded - gap) <= (jitter if gap else 0)
        if gap:
            assert not y[
                round(len(y) / 2) - rate // 3 : round(len(y) / 2) + rate // 3
            ].any()


def test_multiple_rounded_pts_gaps_have_no_accumulated_drift(tmp_path):
    path = tmp_path / "coarse.mkv"
    count, rate, gap = 1024, 44100, 2319
    offsets = [i * count + (i // 7) * gap for i in range(350)]
    _write_track(path, offsets, count=count, rate=rate)
    y, sr = media_decode.decode_media(path)
    # Matroska 的毫秒时基有最多半格取整误差。每个间隙单独四舍五入会不断积累。
    assert sr == rate
    positions = np.flatnonzero(y[:, 0])
    assert len(positions) == count * len(offsets)
    starts = positions[::count]
    np.testing.assert_array_equal(
        y[starts, 0], (4000 + np.arange(len(offsets))) / 32768
    )
    assert np.max(np.abs(starts - offsets)) <= 23
    assert abs(len(y) - offsets[-1] - count) <= 23


def test_limit_synthetic_silence_across_all_gaps(tmp_path, monkeypatch):
    path = tmp_path / "sparse.mkv"
    _write_track(path, [0, 3200, 6400], stereo=True)
    monkeypatch.setattr(media_decode, "_MAX_GAP_BYTES", 1600 * 2 * 4)
    with pytest.raises(AudioLoadError, match="时间戳"):
        load_master_audio(path)


def test_limit_accounts_for_analysis_rate_when_source_is_low(tmp_path, monkeypatch):
    path = tmp_path / "low.mkv"
    _write_track(path, [0, 2000], rate=1000, count=1000)
    monkeypatch.setattr(media_decode, "_MAX_GAP_BYTES", 16000 * 4 - 1)
    with pytest.raises(AudioLoadError, match="时间戳"):
        load_audio(path)


def test_absurd_timestamp_rejected_before_allocating(tmp_path):
    path = tmp_path / "damaged.mkv"
    _write_track(path, [0, 16000 * 86400])
    with pytest.raises(AudioLoadError, match="时间戳"):
        media_decode.decode_media(path)


def test_clock_resets_on_missing_pts_different_time_base_and_negative_jump():
    clock = media_decode._FrameClock(16000)
    ms = Fraction(1, 1000)
    tick = Fraction(1, 16000)
    frames = [
        (-1120, ms),
        (-1020, ms),
        (-920, ms),
        (None, ms),
        (300, ms),
        (400, ms),
        (8000, tick),
        (9600, tick),
        (0, tick),
        (1600, tick),
        (3200, tick),
        (5000, None),
        (6000, ms),
        (6100, ms),
        (6200, ms),
        (6210, ms),
        (6400, ms),
    ]
    assert all(clock.adjustment(p, tb, 1600) == 0 for p, tb in frames)
    assert clock.adjustment(6600, ms, 1600) == 1600


def test_repeated_timestamp_and_wrap_do_not_duplicate_or_remove_audio():
    clock = media_decode._FrameClock(48000)
    tick = Fraction(1, 90000)
    wrap = 2**33
    stamps = [wrap - 5400, wrap - 3600, wrap - 1800, 0, 1800, 1800, 5400, 7200]
    assert [clock.adjustment(p, tick, 960) for p in stamps] == [0] * len(stamps)
    assert clock.adjustment(18000, tick, 960) == 4800


def test_large_origin_and_rounding_do_not_erase_a_small_real_gap():
    tick = Fraction(1, 48000)
    clock = media_decode._FrameClock(48000)
    origin = 2**60
    assert clock.adjustment(origin, tick, 480) == 0
    assert clock.adjustment(origin + 480, tick, 480) == 0
    assert clock.adjustment(origin + 963, tick, 480) == 3


def test_small_persistent_jitter_is_not_deferred_into_next_gap():
    clock = media_decode._FrameClock(16000)
    tick = Fraction(1, 16000)
    stamps = [i * 1601 for i in range(150)]
    assert all(clock.adjustment(p, tick, 1600) == 0 for p in stamps)
    assert clock.adjustment(stamps[-1] + 3200, tick, 1600) == 1600
    assert clock.adjustment(stamps[-1] + 6400, tick, 1600) == 1600


@pytest.mark.parametrize(
    "jitter",
    [
        (0, 2, 0, 0, 0),
        (0, 2, 1),
        (0, 3, 2, 1),
        (0, 2, 2, 2, 1),
        (0, 2, 4, 2),
        (0, 3, 0, 3, 0),
    ],
)
@pytest.mark.parametrize("gap", [0, 1300])
def test_clock_jitter_does_not_grow_into_silence(tmp_path, jitter, gap):
    file = tmp_path / "jitter.mkv"
    stamps = [
        16 * (100 * i + jitter[i % len(jitter)] + (gap if i >= 151 else 0))
        for i in range(301)
    ]
    _write_track(file, stamps)
    y, rate = media_decode.decode_media(file)
    assert rate == 16000
    assert abs(len(y) - (301 * 1600 + gap * 16)) <= 16
    markers = np.flatnonzero(y[:, 0])[::1600]
    actual = np.arange(301) * 1600
    actual[151:] += 16 * gap
    # 真空档紧接尚未回调的时间戳时，不能区分局部抖动与空档本身。
    # 紧邻处最多相差输入的抖动幅度，其余位置不许累计超出一个时钟格。
    diff = np.abs(markers - actual)
    assert diff.max() <= 16 * max(jitter)
    assert diff[np.abs(np.arange(301) - 151) > len(jitter)].max() <= 16


def test_ten_ms_frames_with_a_recurring_two_ms_excursion(tmp_path):
    path = tmp_path / "frames.mkv"
    stamps = [i * 160 + (32 if i % 5 == 3 else 0) for i in range(90)]
    _write_track(path, stamps, count=160)
    y, _ = media_decode.decode_media(path)
    expected = np.repeat((4000 + np.arange(90)) / 32768, 160)
    np.testing.assert_array_equal(y[:, 0], expected)


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
@pytest.mark.parametrize("radius_ms", [1, 2, 5])
def test_cumulative_clock_preserves_multiple_real_gaps_under_jitter(rate, radius_ms):
    rng = np.random.default_rng(1315)
    lengths = rng.integers(rate // 30, rate // 5, 500)
    jitter = rng.integers(-radius_ms, radius_ms + 1, len(lengths))
    jitter[0] = jitter[-1] = 0
    gaps = np.zeros(len(lengths), dtype=int)
    gaps[125::125] = rate
    expected = np.cumsum(np.r_[0, lengths[:-1]] + gaps)
    stamps = np.rint(expected * 1000 / rate).astype(int) + jitter
    clock = media_decode._FrameClock(rate)
    pending = []
    for i, (stamp, n) in enumerate(zip(stamps, lengths, strict=True)):
        change = clock.adjustment(int(stamp), Fraction(1, 1000), int(n))
        media_decode._record_gap(pending, i, change)
    added = np.zeros_like(gaps)
    for index, size in pending:
        added[index] += size
    error = 1000 * np.cumsum(added - gaps) / rate
    assert np.max(np.abs(error)) < radius_ms + 2
    assert abs(error[-1]) < 2


def test_immediate_return_from_spurious_out_of_order_timestamp():
    clock = media_decode._FrameClock(16000)
    changes = [
        clock.adjustment(s, Fraction(1, 1000), 1600)
        for s in [0, 100, 90000, 300, 400, 500, 800]
    ]
    assert changes[:2] == [0, 0]
    assert changes[2] == -changes[3] > 0
    assert changes[4:] == [0, 0, 3200]


@pytest.mark.parametrize(
    ("rate", "count", "step", "frames"),
    [
        (44100, 1024, 23, 6001),
        (48000, 1024, 21, 4001),
        (16000, 1600, 99, 501),
        (44100, 1024, 24, 1601),
    ],
)
@pytest.mark.parametrize("late", [False, True])
def test_coarse_packet_clock_drift_cannot_erase_a_genuine_gap(
    tmp_path, rate, count, step, frames, late
):
    path = tmp_path / "drift.mkv"
    # 录制端把每个包的 23.22 ms 先截成 23 ms，再不断累加。
    # 累积偏差会超过 1.3 秒，不能抹掉录音开头或尾部的明显跳跃。
    first = frames - 2 if late else 2
    stamps = [
        round(rate * (i * step + (1300 if i >= first else 0)) / 1000)
        for i in range(frames)
    ]
    _write_track(path, stamps, rate=rate, count=count)
    y, _ = media_decode.decode_media(path)
    gap = len(y) - frames * count
    assert abs(gap / rate - 1.3) < 0.008
    assert not y[first * count : first * count + gap].any()
    assert np.count_nonzero(y) == frames * count


@pytest.mark.parametrize("size", [4, 5, 12, 30])
def test_multi_step_return_can_cancel_a_sub_packet_jump(size):
    clock = media_decode._FrameClock(16000)
    offsets = [0, *range(size, 0, -1)] * 30 + [0]
    changes = [
        clock.adjustment(i * 100 + offset, Fraction(1, 1000), 1600)
        for i, offset in enumerate(offsets)
    ]
    assert 0 <= sum(changes) <= 16


@pytest.mark.parametrize("late", [False, True])
def test_truncated_durations_alternating_with_exact_packets(tmp_path, late):
    # 511 点截至 31ms，480 点恰好 30ms。零误差包不会扭转前一包的偏差。
    path = tmp_path / "variable.mkv"
    lengths = [511, 480] * 1500
    first = len(lengths) - 2 if late else 2
    stamps = []
    stamp = 0
    for i, length in enumerate(lengths):
        if i == first:
            stamp += 1300
        stamps.append(stamp * 16)
        stamp += length // 16
    _write_track(path, stamps, count=lengths)
    y, rate = media_decode.decode_media(path)
    start = sum(lengths[:first])
    gap = len(y) - sum(lengths)
    assert abs(gap / rate - 1.3) < 0.008
    assert not y[start : start + gap].any()
    assert np.count_nonzero(y) == sum(lengths)
