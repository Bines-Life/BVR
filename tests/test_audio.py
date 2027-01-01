"""音频加载、重采样、电平归一化和媒体容器解码的测试喵。"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from bvr.audio import (
    AudioData,
    load_audio,
    load_audio_pair,
    load_master_audio,
    normalization_parameters,
    normalize_level,
    rms_dbfs,
)
from bvr.errors import AudioLoadError
from bvr.media_decode import decode_media


def test_stereo_is_downmixed_and_resampled() -> None:
    """验证 48 kHz 双声道会先混成单声道再重采样到 16 kHz float32。"""
    sample_rate = 48000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    # 左右声道同频不同幅，混成单声道后振幅应落在两者之间喵。
    left = 0.4 * np.sin(2 * np.pi * 220 * time)
    right = 0.2 * np.sin(2 * np.pi * 220 * time)
    audio = load_audio((np.column_stack([left, right]), sample_rate))
    assert audio.sample_rate == 16000
    assert audio.source_sample_rate == 48000
    assert audio.source_channels == 2
    assert len(audio.samples) == 16000
    assert audio.samples.dtype == np.float32
    assert audio.clipping_ratio == 0.0


@pytest.mark.parametrize("dtype", ["i1", ">i2", "i4", "i8", "u1", ">u2", "u4", ">u8"])
def test_integer_pcm_preserves_levels_and_quiet_samples(dtype, monkeypatch):
    monkeypatch.setattr("bvr.audio._STAT_CHUNK_SAMPLES", 2)
    scale = 1 << (8 * np.dtype(dtype).itemsize - 1)
    zero = scale if np.dtype(dtype).kind == "u" else 0
    values = [-scale, -scale // 4, -1, 0, 1, scale // 2, scale - 1]
    pcm = np.array([zero + v for v in values], dtype=dtype)
    original = pcm.copy()
    pcm.setflags(write=False)
    expected = np.array([v / scale for v in values], dtype=np.float32)

    source = (pcm, np.int32(16000))
    master, analysis = load_audio_pair(source)
    np.testing.assert_array_equal(master.samples[:, 0], expected)
    np.testing.assert_array_equal(analysis.samples, expected)
    np.testing.assert_array_equal(load_master_audio(source).samples, master.samples)
    np.testing.assert_array_equal(load_audio(source).samples, expected)
    assert analysis.clipping_ratio == np.mean(np.abs(expected) >= 0.999)
    np.testing.assert_array_equal(pcm, original)


def test_stereo_int16_views_match_decoded_wav(tmp_path):
    # 与文件解码对照，覆盖非连续视图、不同声道电平和非整数倍重采样。
    rng = np.random.default_rng(10)
    pcm = rng.integers(-12000, 12000, size=(4411, 4), dtype=np.int16)[:, ::2]
    assert not pcm.flags.c_contiguous
    original = pcm.copy()
    path = tmp_path / "speech.wav"
    sf.write(path, pcm, 44100, subtype="PCM_16")
    master, analysis = load_audio_pair((pcm, 44100))
    for source in (path, path.read_bytes()):
        from_file, mono = load_audio_pair(source)
        np.testing.assert_array_equal(master.samples, from_file.samples)
        np.testing.assert_array_equal(analysis.samples, mono.samples)
        assert analysis.clipping_ratio == mono.clipping_ratio == 0.0
    np.testing.assert_array_equal(pcm, original)


def test_float_pair_downmix_precedes_channel_clipping():
    pcm = np.array([[1.6, -0.2], [-1.5, 0.25]], dtype=np.float64)
    pcm.setflags(write=False)
    master, analysis = load_audio_pair((pcm, 16000))
    np.testing.assert_allclose(master.samples, [[1, -0.2], [-1, 0.25]])
    np.testing.assert_allclose(analysis.samples, [0.7, -0.625])
    np.testing.assert_allclose(load_master_audio((pcm, 16000), clip=False).samples, pcm)


@pytest.mark.parametrize(
    "rate",
    [
        0,
        -1,
        1,
        999,
        768001,
        2147483647,
        10**400,
        16000.5,
        True,
        np.bool_(True),
        "16000",
        None,
        np.nan,
    ],
)
def test_invalid_rates_are_audio_load_errors(rate):
    pcm = np.ones(10, np.float32)
    for load in (load_audio, load_master_audio, load_audio_pair):
        with pytest.raises(AudioLoadError, match="采样率"):
            load((pcm, rate))
    with pytest.raises(AudioLoadError, match="采样率"):
        load_audio((pcm, 16000), target_rate=rate)


@pytest.mark.parametrize(
    "source",
    [
        (np.zeros((3, 0)), 16000),
        (np.zeros((0, 2)), 16000),
        (np.zeros(4, dtype=np.complex64), 16000),
        (np.ones(4, dtype=bool), 16000),
        AudioData(np.zeros((4, 1)), 16000, 16000),
        AudioData(np.zeros(4, dtype=np.int16), 16000, 16000),
    ],
)
def test_invalid_pcm_rejected_consistently(source):
    for load in (load_audio, load_master_audio, load_audio_pair):
        with pytest.raises(AudioLoadError):
            load(source)


@pytest.mark.parametrize("writable", [True, False])
def test_float64_normalization_centers_once_without_mutating_input(
    writable, monkeypatch
):
    monkeypatch.setattr("bvr.audio._STAT_CHUNK_SAMPLES", 2)
    pcm = np.array([1, 0, 0.5, 0.75, 0.25], dtype=np.float64)
    original = pcm.copy()
    pcm.setflags(write=writable)
    mean, gain, silent = normalization_parameters(pcm)
    assert mean == 0.5 and not silent
    np.testing.assert_array_equal(pcm, original)
    np.testing.assert_allclose(normalize_level(pcm), (original - mean) * gain)
    np.testing.assert_array_equal(pcm, original)


def test_downmix_cleans_and_clips_each_chunk(monkeypatch) -> None:
    monkeypatch.setattr("bvr.audio._STAT_CHUNK_SAMPLES", 2)
    stereo = np.array(
        [[0.25, 0.75], [np.nan, 0], [2, 1], [-np.inf, 0], [-2, -1]],
        dtype=np.float32,
    )
    stereo.setflags(write=False)

    audio = load_audio((stereo, 16000))

    assert audio.samples.dtype == np.float32
    np.testing.assert_array_equal(audio.samples, [0.5, 0.0, 1.0, -1.0, -1.0])
    assert audio.clipping_ratio == 0.5


def test_direct_array_without_rate_is_rejected() -> None:
    """验证只传裸数组不带采样率会被拒绝，报错里要提到采样率。"""
    with pytest.raises(AudioLoadError, match="采样率"):
        load_audio(np.zeros(16000, dtype=np.float32))


def test_audio_data_is_reused_at_target_rate() -> None:
    """验证已经是 16 kHz 的 `AudioData` 会被原样返回，不做多余拷贝。"""
    source = AudioData(
        samples=np.linspace(-0.2, 0.2, 16000, dtype=np.float32),
        sample_rate=16000,
        source_sample_rate=16000,
    )
    assert load_audio(source) is source


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e300])
@pytest.mark.parametrize("rate", [16000, 44100])
def test_preprocessed_invalid_samples_rejected_before_resampling(
    value, rate, monkeypatch
):
    monkeypatch.setattr("bvr.audio._STAT_CHUNK_SAMPLES", 2)
    monkeypatch.setattr(
        "bvr.audio._resample", lambda *_: pytest.fail("unexpected resample")
    )
    data = np.array([0, 0, value], np.float64 if value == 1e300 else np.float32)
    invalid = AudioData(data, rate, rate)
    for load in (load_audio, load_master_audio, load_audio_pair):
        with pytest.raises(AudioLoadError, match="非有限"):
            load(invalid)


@pytest.mark.parametrize(
    "duration", [np.nan, -np.inf, np.inf, 0.0, -0.1, 0.3, 3, True, "1.0", 10**400]
)
def test_preprocessed_invalid_duration_rejected(duration):
    source = AudioData(
        np.ones(16000, np.float32), 16000, 16000, source_duration_seconds=duration
    )
    with pytest.raises(AudioLoadError, match="来源时长"):
        load_audio_pair(source)


def test_preprocessed_duration_survives_resampling_rounding_and_keeps_overshoot():
    # 44.1 kHz 原始末帧在重采样后不是整数帧，需保留原始时长。
    waveform = np.linspace(-0.9, 0.9, 44113, dtype=np.float32)
    audio = load_audio((waveform, 44100))
    for target_rate in (8000, 22050, 48000, 16000):
        audio = load_audio(audio, target_rate=target_rate)
        assert audio.source_duration_seconds == len(waveform) / 44100
    pcm = np.full(16003, 1.05, dtype=np.float32)
    pcm.setflags(write=False)
    source = AudioData(pcm, 16000, 44100, source_duration_seconds=1.0)
    master, analysis = load_audio_pair(source)
    assert analysis is source and analysis.samples is pcm
    assert analysis.samples.max() > 1 and master.samples.max() == 1


def test_preprocessed_resampling_does_not_accumulate_tail_padding():
    # 互质的低采样率连续向上取整会让末尾累计多出数毫秒。
    original = np.ones(16001, np.float32)
    audio = load_audio((original, 16000))
    for rate in (1001, 1003, 1007, 16000):
        audio = load_audio(audio, target_rate=rate)
    assert len(audio.samples) == len(original)
    assert load_audio(audio) is audio


def test_preprocessed_resample_rejects_float32_overflow():
    source = AudioData(np.full(1000, np.finfo(np.float32).max), 8000, 8000)
    with pytest.raises(AudioLoadError, match="非有限"):
        load_audio(source)


@pytest.mark.parametrize("rate", [1000, 768000])
def test_supported_rate_endpoints(rate):
    pcm = np.ones(3, np.float32)
    pair = load_audio_pair((pcm, rate), target_rate=rate)
    assert pair[0].sample_rate == pair[1].sample_rate == rate


def test_wav_file_preserves_master_layout(tmp_path) -> None:
    """验证 WAV 走 master 加载时保留原采样率和声道布局，分析路径才重采样。"""
    sample_rate = 44100
    time = np.arange(4410, dtype=np.float32) / sample_rate
    stereo = np.column_stack(
        [
            0.4 * np.sin(2 * np.pi * 220 * time),
            0.2 * np.sin(2 * np.pi * 440 * time),
        ]
    ).astype(np.float32)
    path = tmp_path / "source.wav"
    sf.write(path, stereo, sample_rate, subtype="FLOAT")

    master = load_master_audio(path)
    analysis = load_audio(path)

    assert master.sample_rate == sample_rate
    assert master.channels == 2
    assert master.frame_count == len(stereo)
    assert np.allclose(master.samples, stereo)
    # 分析路径则统一成 16 kHz 单声道，4410 点缩成 1600 点。
    assert analysis.source_sample_rate == sample_rate
    assert analysis.source_channels == 2
    assert len(analysis.samples) == 1600


def test_normalize_level_sets_rms_without_exceeding_peak_ceiling() -> None:
    """验证电平归一化能命中目标 RMS，同时峰值不越过上限。"""
    samples = np.linspace(-0.02, 0.02, 16000, dtype=np.float32)
    normalized = normalize_level(samples, target_rms_dbfs=-20.0, peak_ceiling_dbfs=-1.0)
    measured = rms_dbfs(normalized)
    assert measured is not None
    assert measured == pytest.approx(-20.0, abs=0.2)
    # 峰值上限 -1 dBFS 换算成线性约 0.891，留 1e-6 的浮点误差余量。
    assert float(np.max(np.abs(normalized))) <= 10 ** (-1.0 / 20.0) + 1e-6


def test_silence_stays_silent() -> None:
    """验证全零输入归一化后还是全零，不能除以零变成 nan。"""
    normalized = normalize_level(np.zeros(1000, dtype=np.float32))
    assert np.array_equal(normalized, np.zeros(1000, dtype=np.float32))


def _write_media_fixture(path: Path, *, include_audio: bool = True) -> None:
    """写一个极小的 MP4 夹具：5 fps 的 16x16 视频，外加默认/非默认两条 AAC 音轨喵。"""
    with av.open(str(path), "w") as output:
        video = output.add_stream("mpeg4", rate=5)
        video.width = 16
        video.height = 16
        video.pix_fmt = "yuv420p"

        first_audio = None
        default_audio = None
        if include_audio:
            # 第一条是 16 kHz 单声道但非默认轨，第二条 24 kHz 立体声才是默认轨。
            first_audio = output.add_stream("aac", rate=16000)
            first_audio.layout = "mono"
            default_audio = output.add_stream("aac", rate=24000)
            default_audio.layout = "stereo"
            default_audio.disposition = av.stream.Disposition.default

        # 只塞 2 帧视频，亮度一帧 0、一帧 80，足够占个视频流就行。
        for index in range(2):
            image = np.full((16, 16, 3), index * 80, dtype=np.uint8)
            video_frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            video_frame.pts = index
            for packet in video.encode(video_frame):
                output.mux(packet)
        for packet in video.encode():
            output.mux(packet)

        if not include_audio:
            return
        assert first_audio is not None
        assert default_audio is not None

        def audio_frame(rate: int, channels: int) -> av.AudioFrame:
            """造一帧 0.2 秒的 440 Hz 正弦，按声道数决定单声道还是双声道平面。"""
            time = np.arange(round(rate * 0.2), dtype=np.float32) / rate
            mono = 0.3 * np.sin(2 * np.pi * 440 * time)
            array = mono[None, :] if channels == 1 else np.stack([mono, 0.5 * mono])
            frame = av.AudioFrame.from_ndarray(
                array.astype(np.float32),
                format="fltp",
                layout="mono" if channels == 1 else "stereo",
            )
            frame.sample_rate = rate
            frame.pts = 0
            return frame

        for stream, frame in (
            (first_audio, audio_frame(16000, 1)),
            (default_audio, audio_frame(24000, 2)),
        ):
            for packet in stream.encode(frame):
                output.mux(packet)
        for stream in (first_audio, default_audio):
            for packet in stream.encode():
                output.mux(packet)


def test_media_container_preserves_master_and_ignores_video(tmp_path) -> None:
    """验证容器里的默认音轨被选作 master，且 24 kHz 立体声不会被视频流干扰。"""
    media = tmp_path / "clip.mp4"
    _write_media_fixture(media)

    master = load_master_audio(media)
    analysis = load_audio(media)

    assert master.sample_rate == 24000
    assert master.channels == 2
    # 0.2 秒 × 24 kHz = 4800 帧，容器计时抖动最多放宽到 0.3 秒。
    assert 4800 <= master.frame_count <= 7200
    assert np.isfinite(master.samples).all()
    assert float(np.max(np.abs(master.samples))) > 0.1
    assert analysis.sample_rate == 16000
    assert analysis.source_sample_rate == 24000
    assert analysis.source_channels == 2
    assert len(analysis.samples) > 0
    assert np.isfinite(analysis.samples).all()


def test_media_container_decodes_default_stream_from_bytes(tmp_path) -> None:
    """验证直接传媒体字节也能解码出默认音轨，结果和按路径加载一致。"""
    media = tmp_path / "clip.mp4"
    _write_media_fixture(media)
    payload = media.read_bytes()

    master = load_master_audio(payload)
    analysis = load_audio(payload)
    decoded, sample_rate = decode_media(payload)

    assert master.sample_rate == 24000
    assert master.channels == 2
    assert analysis.source_sample_rate == 24000
    assert analysis.source_channels == 2
    assert sample_rate == 24000
    assert decoded.shape[1] == 2
    assert decoded.dtype == np.float32


def test_video_without_audio_reports_load_error(tmp_path) -> None:
    """验证只有视频没有音轨的文件会报「媒体不包含音频流」。"""
    media = tmp_path / "video-only.mp4"
    _write_media_fixture(media, include_audio=False)

    with pytest.raises(AudioLoadError, match="媒体不包含音频流"):
        load_audio(media)


def test_corrupt_media_preserves_audio_load_error(tmp_path) -> None:
    """验证损坏的媒体文件或字节流都会报 `AudioLoadError`，并带上对应来源说明。"""
    media = tmp_path / "broken.bin"
    media.write_bytes(b"not audio")

    # 按路径加载时错误信息里要带出文件名 broken.bin 喵。
    with pytest.raises(AudioLoadError, match="无法解码音频文件 broken.bin"):
        load_audio(media)
    with pytest.raises(AudioLoadError, match="无法解码音频字节"):
        load_audio(b"not audio")
