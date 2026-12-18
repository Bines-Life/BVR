from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from bvr.audio import (
    AudioData,
    load_audio,
    load_master_audio,
    normalize_level,
    rms_dbfs,
)
from bvr.errors import AudioLoadError
from bvr.media_decode import decode_media


def test_stereo_is_downmixed_and_resampled() -> None:
    sample_rate = 48000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    left = 0.4 * np.sin(2 * np.pi * 220 * time)
    right = 0.2 * np.sin(2 * np.pi * 220 * time)
    audio = load_audio((np.column_stack([left, right]), sample_rate))
    assert audio.sample_rate == 16000
    assert audio.source_sample_rate == 48000
    assert audio.source_channels == 2
    assert len(audio.samples) == 16000
    assert audio.samples.dtype == np.float32
    assert audio.clipping_ratio == 0.0


def test_direct_array_without_rate_is_rejected() -> None:
    with pytest.raises(AudioLoadError, match="采样率"):
        load_audio(np.zeros(16000, dtype=np.float32))


def test_audio_data_is_reused_at_target_rate() -> None:
    source = AudioData(
        samples=np.linspace(-0.2, 0.2, 16000, dtype=np.float32),
        sample_rate=16000,
        source_sample_rate=16000,
    )
    assert load_audio(source) is source


def test_wav_file_preserves_master_layout(tmp_path) -> None:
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
    assert analysis.source_sample_rate == sample_rate
    assert analysis.source_channels == 2
    assert len(analysis.samples) == 1600


def test_normalize_level_sets_rms_without_exceeding_peak_ceiling() -> None:
    samples = np.linspace(-0.02, 0.02, 16000, dtype=np.float32)
    normalized = normalize_level(samples, target_rms_dbfs=-20.0, peak_ceiling_dbfs=-1.0)
    measured = rms_dbfs(normalized)
    assert measured is not None
    assert measured == pytest.approx(-20.0, abs=0.2)
    assert float(np.max(np.abs(normalized))) <= 10 ** (-1.0 / 20.0) + 1e-6


def test_silence_stays_silent() -> None:
    normalized = normalize_level(np.zeros(1000, dtype=np.float32))
    assert np.array_equal(normalized, np.zeros(1000, dtype=np.float32))


def _write_media_fixture(path: Path, *, include_audio: bool = True) -> None:
    with av.open(str(path), "w") as output:
        video = output.add_stream("mpeg4", rate=5)
        video.width = 16
        video.height = 16
        video.pix_fmt = "yuv420p"

        first_audio = None
        default_audio = None
        if include_audio:
            first_audio = output.add_stream("aac", rate=16000)
            first_audio.layout = "mono"
            default_audio = output.add_stream("aac", rate=24000)
            default_audio.layout = "stereo"
            default_audio.disposition = av.stream.Disposition.default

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
    media = tmp_path / "clip.mp4"
    _write_media_fixture(media)

    master = load_master_audio(media)
    analysis = load_audio(media)

    assert master.sample_rate == 24000
    assert master.channels == 2
    assert 4800 <= master.frame_count <= 7200
    assert np.isfinite(master.samples).all()
    assert float(np.max(np.abs(master.samples))) > 0.1
    assert analysis.sample_rate == 16000
    assert analysis.source_sample_rate == 24000
    assert analysis.source_channels == 2
    assert len(analysis.samples) > 0
    assert np.isfinite(analysis.samples).all()


def test_media_container_decodes_default_stream_from_bytes(tmp_path) -> None:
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
    media = tmp_path / "video-only.mp4"
    _write_media_fixture(media, include_audio=False)

    with pytest.raises(AudioLoadError, match="媒体不包含音频流"):
        load_audio(media)


def test_corrupt_media_preserves_audio_load_error(tmp_path) -> None:
    media = tmp_path / "broken.bin"
    media.write_bytes(b"not audio")

    with pytest.raises(AudioLoadError, match="无法解码音频文件 broken.bin"):
        load_audio(media)
    with pytest.raises(AudioLoadError, match="无法解码音频字节"):
        load_audio(b"not audio")
