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
    count: int = 1600,
    codec: str = "pcm_s16le",
    stereo: bool = False,
):
    with av.open(str(path), "w") as container:
        output = container.add_stream(codec, rate=rate)
        output.layout = "stereo" if stereo else "mono"
        for i, stamp in enumerate(stamps):
            mono = np.full(count, 4000 + i, dtype="int16")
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
    assert all(clock.gap_before(p, tb, 1600) == 0 for p, tb in frames)
    assert clock.gap_before(6600, ms, 1600) == 1600


def test_repeated_timestamp_and_wrap_do_not_duplicate_or_remove_audio():
    clock = media_decode._FrameClock(48000)
    tick = Fraction(1, 90000)
    wrap = 2**33
    stamps = [wrap - 5400, wrap - 3600, wrap - 1800, 0, 1800, 1800, 5400, 7200]
    assert [clock.gap_before(p, tick, 960) for p in stamps] == [0] * len(stamps)
    assert clock.gap_before(18000, tick, 960) == 4800


def test_large_origin_and_rounding_do_not_erase_a_small_real_gap():
    tick = Fraction(1, 48000)
    clock = media_decode._FrameClock(48000)
    origin = 2**60
    assert clock.gap_before(origin, tick, 480) == 0
    assert clock.gap_before(origin + 480, tick, 480) == 0
    assert clock.gap_before(origin + 963, tick, 480) == 3


def test_small_persistent_jitter_is_not_deferred_into_next_gap():
    clock = media_decode._FrameClock(16000)
    tick = Fraction(1, 16000)
    stamps = [i * 1601 for i in range(150)]
    assert all(clock.gap_before(p, tick, 1600) == 0 for p in stamps)
    assert clock.gap_before(stamps[-1] + 3200, tick, 1600) == 1600
    assert clock.gap_before(stamps[-1] + 6400, tick, 1600) == 1600
