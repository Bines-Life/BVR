from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import bvr.audio as audio_module
from bvr.audio import (
    AudioData,
    load_audio,
    load_master_audio,
    normalize_level,
    rms_dbfs,
)
from bvr.errors import AudioLoadError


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


def test_afconvert_fallback_preserves_master_layout(tmp_path, monkeypatch) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video container")
    sample_rate = 44100
    time = np.arange(4410, dtype=np.float32) / sample_rate
    stereo = np.column_stack(
        [
            0.4 * np.sin(2 * np.pi * 220 * time),
            0.2 * np.sin(2 * np.pi * 440 * time),
        ]
    ).astype(np.float32)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(list(command))
        output = command[-1]
        sf.write(output, stereo, sample_rate, subtype="PCM_16")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(
        audio_module.shutil,
        "which",
        lambda name: "/usr/bin/afconvert" if name == "afconvert" else None,
    )
    monkeypatch.setattr(audio_module.subprocess, "run", fake_run)

    master = load_master_audio(video)
    analysis = load_audio(video)

    assert len(calls) == 2
    assert all(call[0] == "/usr/bin/afconvert" for call in calls)
    assert all(call[1:5] == ["-f", "WAVE", "-d", "LEI16"] for call in calls)
    assert master.sample_rate == sample_rate
    assert master.channels == 2
    assert master.frame_count == len(stereo)
    assert np.allclose(master.samples, stereo, atol=1e-4)
    assert analysis.sample_rate == 16000
    assert analysis.source_sample_rate == sample_rate
    assert analysis.source_channels == 2
    assert len(analysis.samples) == 1600


def test_afconvert_failure_falls_back_to_ffmpeg(tmp_path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video container")
    pcm = np.linspace(-0.25, 0.25, 1600, dtype="<f4")
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(list(command))
        if command[0] == "/usr/bin/afconvert":
            return SimpleNamespace(returncode=1, stdout=b"", stderr=b"failed")
        return SimpleNamespace(returncode=0, stdout=pcm.tobytes(), stderr=b"")

    def fake_which(name: str) -> str | None:
        return {
            "afconvert": "/usr/bin/afconvert",
            "ffmpeg": "/usr/bin/ffmpeg",
        }.get(name)

    monkeypatch.setattr(audio_module.shutil, "which", fake_which)
    monkeypatch.setattr(audio_module.subprocess, "run", fake_run)

    analysis = load_audio(media)

    assert [call[0] for call in calls] == ["/usr/bin/afconvert", "/usr/bin/ffmpeg"]
    assert analysis.source_sample_rate == 16000
    assert analysis.source_channels == 1
    assert np.allclose(analysis.samples, pcm)


def test_failed_external_decoders_preserve_audio_load_error(
    tmp_path, monkeypatch
) -> None:
    media = tmp_path / "broken.bin"
    media.write_bytes(b"not audio")
    monkeypatch.setattr(audio_module.shutil, "which", lambda name: None)

    with pytest.raises(AudioLoadError, match="无法解码音频文件 broken.bin"):
        load_audio(media)
