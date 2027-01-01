"""显式选区的合窗、留白和重采样应保留原有时钟，送给识别器的声音限于选区。"""

from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import Transcriber
from bvr.asr.clip_audio import sparse_windows
from bvr.audio import AudioData, load_audio
from bvr.timeline import TimelineClip
from bvr.vad import SpeechSegment


def _blocks(source, clips):
    engine = object.__new__(Transcriber)
    engine._decode = Mock(return_value=None)
    engine.transcribe(source, clips=clips, offset_ms=357)
    return [(call.args[1], call.args[0]) for call in engine._decode.call_args_list]


def _reference(samples, rate, clips):
    """直接以各样本时间判定是否落在半开选区内，不复用运行时的坐标换算。"""

    def selected(size, hz):
        ticks = np.arange(size) * 1000
        keep = np.zeros(size, dtype=bool)
        for clip in clips:
            keep |= (ticks >= clip.start_ms * hz) & (ticks < clip.end_ms * hz)
        return keep

    raw = np.where(selected(len(samples), rate), samples, 0)
    expected = load_audio((raw, rate)).samples
    return np.where(selected(len(expected), 16000), expected, 0)


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 44100, 44101, 48000, 192000])
def test_clip_union_isolates_source_and_resampled_grids(tmp_path, rate):
    # 相邻选区跨过 300 ms 的静音合成一窗，301 ms 的间隙仍分窗。
    clips = [
        TimelineClip(2024, 2167),
        TimelineClip(1111, 1222),
        TimelineClip(1522, 1723),
        TimelineClip(1105, 1111),
        TimelineClip(1112, 1201),
        TimelineClip(1522, 1723),
        TimelineClip(6100, 6200),
    ]
    samples = np.random.default_rng(73).uniform(-0.5, 0.5, 6 * rate + rate // 8 + 3)
    own = np.empty((len(samples), 2), dtype=np.float32)
    own[:, 0] = samples
    own[:, 1] = 1
    raw = own[:, 0]
    before = raw.copy()
    raw.setflags(write=False)
    expected = _reference(raw, rate, clips)
    path = tmp_path / "sparse.wav"
    sf.write(path, raw, rate, subtype="FLOAT")
    spans = [(1005 * 16, 1823 * 16), (1924 * 16, 2267 * 16), (6000 * 16, len(expected))]
    regions = [(c.start_ms * 16, c.end_ms * 16) for c in clips]
    assert sparse_windows(path, regions, isolate=True) is not None
    for source in (path, path.read_bytes(), (raw, rate), AudioData(raw, rate, rate)):
        blocks = _blocks(source, iter(clips))
        for (start, data), (left, right) in zip(blocks, spans, strict=True):
            assert start == left
            np.testing.assert_array_equal(data, expected[left:right])
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(own[:, 1], 1)


@pytest.mark.parametrize("rate", [8000, 11025, 44100, 48000])
def test_one_sample_outside_silent_core_cannot_bleed_through_filter(tmp_path, rate):
    samples = np.zeros(rate * 8, dtype=np.float32)
    clip = TimelineClip(1001, 1002)
    start = (clip.start_ms * rate + 999) // 1000
    stop = (clip.end_ms * rate + 999) // 1000
    samples[start - 1] = 0.9
    samples[stop] = -0.7
    path = tmp_path / "silent.wav"
    sf.write(path, samples, rate, subtype="FLOAT")
    naive = load_audio(path).samples[clip.start_ms * 16 : clip.end_ms * 16]
    assert np.any(naive)
    for source in (path, (samples, rate)):
        ((left, data),) = _blocks(source, [clip])
        assert left == 901 * 16 and len(data) == 201 * 16
        assert not np.any(data)


def test_clip_selection_keeps_whole_file_channel_decision(tmp_path):
    rate = 16000
    path = tmp_path / "stereo.wav"
    samples = np.tile(np.array([0.25, -0.25]), (rate * 8, 1))
    for inverted in (True, False):
        if not inverted:
            samples[-1, 1] = np.nextafter(-0.25, 0.0)
        sf.write(path, samples, rate, subtype="DOUBLE")
        for source in (path, path.read_bytes(), (samples, rate)):
            ((start, data),) = _blocks(source, [TimelineClip(2000, 3000)])
            assert start == 1900 * 16
            assert not np.any(data[:1600]) and not np.any(data[-1600:])
            np.testing.assert_array_equal(data[1600:-1600], 0.25 if inverted else 0)


def test_context_for_automatic_detection_is_unchanged():
    engine = object.__new__(Transcriber)
    engine._decode = Mock(return_value=None)
    engine._vad = Mock()
    engine._vad.segments.return_value = [SpeechSegment(16000, 32000)]
    pcm = np.ones(48000, dtype=np.float32)
    engine.transcribe((pcm, 16000))
    chunk, start = engine._decode.call_args.args[:2]
    assert start == 14400 and len(chunk) == 19200
    np.testing.assert_array_equal(chunk, 1)


@pytest.mark.parametrize("clock", [np.int16, np.uint16, np.int32, np.uint32, np.uint64])
def test_fixed_width_milliseconds_do_not_overflow(tmp_path, clock):
    rate = 44100
    pcm = np.full(12 * rate, 0.25, dtype=np.float32)
    path = tmp_path / "selected.wav"
    sf.write(path, pcm, rate, subtype="FLOAT")
    clips = [TimelineClip(clock(10000), clock(11000))]
    ((left, expected),) = _blocks((pcm, rate), [TimelineClip(10000, 11000)])
    assert left == 9900 * 16 and np.count_nonzero(expected) == 16000
    with np.errstate(over="raise"):
        for source in (path, (pcm, rate)):
            ((start, samples),) = _blocks(source, clips)
            assert type(start) is int and start == left
            np.testing.assert_array_equal(samples, expected)


def test_sdk_clip_bounds_are_cropped_but_never_silently_rounded():
    source = (np.ones(16000, dtype=np.float32), 16000)
    clips = [TimelineClip(-800, 20), TimelineClip(990, 10**60)]
    first, last = _blocks(source, clips)
    assert first[0] == 0 and np.count_nonzero(first[1]) == 320
    assert last[0] == 890 * 16 and np.count_nonzero(last[1]) == 160
    assert _blocks(source, [TimelineClip(1500, 10**60)]) == []
    for invalid in (False, np.bool_(True), 0.5, np.ma.array(50, mask=True)):
        with pytest.raises(TypeError):
            _blocks(source, [TimelineClip(invalid, 100)])
        with pytest.raises(TypeError):
            _blocks(source, [TimelineClip(0, invalid)])
    ((left, pcm),) = _blocks(
        source, [TimelineClip(np.ma.array(250), np.ma.array(750, mask=False))]
    )
    assert left == 150 * 16 and np.count_nonzero(pcm) == 500 * 16


def test_long_window_and_tail_are_identical_with_noisy_gap_or_silence(tmp_path):
    # 合窗后含边距共 30.001 秒。间隙位于低能量切点搜索区间内。
    rate = 16000
    samples = np.full(80 * rate, 0.2, dtype=np.float32)
    clips = [TimelineClip(1000, 27000), TimelineClip(27300, 30801)]
    reference = _reference(samples, rate, clips)
    path = tmp_path / "long.wav"
    sf.write(path, samples, rate, subtype="FLOAT")
    for source in (path, (samples, rate)):
        first, second = _blocks(source, clips)
        assert first[0] == 900 * 16
        assert first[0] + len(first[1]) == second[0]
        assert 27000 * 16 < second[0] < 27300 * 16
        assert second[0] + len(second[1]) == 30901 * 16
        np.testing.assert_array_equal(
            np.concatenate([first[1], second[1]]), reference[900 * 16 : 30901 * 16]
        )
