"""Audio decoding, downmixing, resampling, level handling, and measurements."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from io import BytesIO
from math import gcd
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import AudioLoadError

AudioInput = Union[str, Path, bytes, "AudioData", tuple[np.ndarray, int]]


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    source_sample_rate: int
    source_channels: int = 1
    clipping_ratio: float = 0.0

    @property
    def duration_seconds(self) -> float:
        return float(len(self.samples)) / float(self.sample_rate)


@dataclass(frozen=True)
class MasterAudio:
    """Decoded source audio at its original sample rate and channel layout."""

    samples: np.ndarray
    sample_rate: int

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def frame_count(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / float(self.sample_rate)


def db_from_amplitude(value: float) -> float | None:
    if not np.isfinite(value) or value <= 0.0:
        return None
    return float(20.0 * np.log10(value))


def rms_dbfs(samples: np.ndarray) -> float | None:
    if len(samples) == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return db_from_amplitude(rms)


def peak_dbfs(samples: np.ndarray) -> float | None:
    if len(samples) == 0:
        return None
    return db_from_amplitude(float(np.max(np.abs(samples))))


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples.astype(np.float32, copy=False)
    divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    result = resample_poly(samples, up, down)
    return np.ascontiguousarray(result, dtype=np.float32)


def _from_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    try:
        data, sample_rate = sf.read(BytesIO(payload), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioLoadError(
            "无法解码音频字节；请使用 WAV、FLAC、OGG 等受支持格式"
        ) from exc
    return data, int(sample_rate)


def _afconvert_decode(path: Path) -> tuple[np.ndarray, int] | None:
    """Decode a media container with macOS afconvert without downmixing."""
    executable = shutil.which("afconvert")
    if executable is None:
        return None
    with tempfile.TemporaryDirectory(prefix="bvr-afconvert-") as directory:
        decoded_path = Path(directory) / "decoded.wav"
        try:
            result = subprocess.run(
                [
                    executable,
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16",
                    str(path),
                    str(decoded_path),
                ],
                capture_output=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0 or not decoded_path.is_file():
                return None
            data, sample_rate = sf.read(
                decoded_path,
                dtype="float32",
                always_2d=True,
            )
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
            return None
    if data.shape[0] == 0:
        return None
    return np.ascontiguousarray(data, dtype=np.float32), int(sample_rate)


def _ffmpeg_decode(path: Path, target_rate: int) -> np.ndarray | None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [
                executable,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(target_rate),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=True)


def _read_file(path: Path, target_rate: int) -> tuple[np.ndarray, int]:
    try:
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        return data, int(sample_rate)
    except Exception as exc:
        afconvert_decoded = _afconvert_decode(path)
        if afconvert_decoded is not None:
            return afconvert_decoded
        decoded = _ffmpeg_decode(path, target_rate)
        if decoded is not None:
            return decoded[:, None], target_rate
        if not path.is_file():
            raise AudioLoadError(f"音频文件不存在：{path}") from exc
        raise AudioLoadError(
            f"无法解码音频文件 {path.name}；请转换为 WAV/FLAC/OGG，或安装 ffmpeg"
        ) from exc


def load_audio(source: AudioInput, *, target_rate: int = 16000) -> AudioData:
    """Decode an input into mono float32 PCM at ``target_rate``.

    Arrays are interpreted as ``(samples,)`` or ``(samples, channels)``. A bare
    array has no reliable sample rate, so callers should pass ``(array, rate)``.
    """
    if isinstance(source, AudioData):
        if source.sample_rate == target_rate:
            return source
        samples = _resample(source.samples, source.sample_rate, target_rate)
        return AudioData(
            samples=samples,
            sample_rate=target_rate,
            source_sample_rate=source.source_sample_rate,
            source_channels=source.source_channels,
            clipping_ratio=source.clipping_ratio,
        )

    if (
        isinstance(source, tuple)
        and len(source) == 2
        and isinstance(source[0], np.ndarray)
    ):
        array, rate = source
        if isinstance(rate, bool) or int(rate) <= 0:
            raise AudioLoadError("音频采样率必须是正整数")
        data = np.asarray(array, dtype=np.float32)
        source_rate = int(rate)
    elif isinstance(source, np.ndarray):
        raise AudioLoadError("直接传入数组时必须同时提供采样率：(samples, sample_rate)")
    elif isinstance(source, bytes):
        data, source_rate = _from_bytes(source)
    elif isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        data, source_rate = _read_file(path, target_rate)
    else:
        raise AudioLoadError(f"不支持的音频输入类型：{type(source).__name__}")

    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise AudioLoadError("音频数组必须是 (samples,) 或 (samples, channels)")
    if data.shape[0] == 0:
        raise AudioLoadError("音频为空")

    source_channels = int(data.shape[1])
    clipping = float(np.mean(np.abs(data) >= 0.999))
    mono = np.mean(data, axis=1, dtype=np.float64).astype(np.float32)
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
    samples = _resample(mono, source_rate, target_rate)
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    return AudioData(
        samples=samples,
        sample_rate=target_rate,
        source_sample_rate=source_rate,
        source_channels=source_channels,
        clipping_ratio=clipping,
    )


def load_master_audio(source: AudioInput, *, fallback_rate: int = 16000) -> MasterAudio:
    """Decode the source without downmixing or resampling when possible."""
    if isinstance(source, AudioData):
        data = np.asarray(source.samples, dtype=np.float32)[:, None]
        sample_rate = source.sample_rate
    elif (
        isinstance(source, tuple)
        and len(source) == 2
        and isinstance(source[0], np.ndarray)
    ):
        array, rate = source
        if isinstance(rate, bool) or int(rate) <= 0:
            raise AudioLoadError("音频采样率必须是正整数")
        data = np.asarray(array, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[0] == 0:
            raise AudioLoadError("主音频数组必须是非空的 (samples, channels)")
        sample_rate = int(rate)
    elif isinstance(source, np.ndarray):
        raise AudioLoadError("直接传入数组时必须同时提供采样率：(samples, sample_rate)")
    elif isinstance(source, bytes):
        data, sample_rate = _from_bytes(source)
    elif isinstance(source, (str, Path)):
        data, sample_rate = _read_file(Path(source).expanduser(), fallback_rate)
    else:
        raise AudioLoadError(f"不支持的音频输入类型：{type(source).__name__}")
    if data.ndim == 1:
        data = data[:, None]
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    data = np.ascontiguousarray(np.clip(data, -1.0, 1.0), dtype=np.float32)
    return MasterAudio(samples=data, sample_rate=sample_rate)


def remove_dc(samples: np.ndarray) -> np.ndarray:
    if len(samples) == 0:
        return samples.astype(np.float32, copy=True)
    centered = samples.astype(np.float64) - float(np.mean(samples, dtype=np.float64))
    return np.ascontiguousarray(centered, dtype=np.float32)


def normalize_level(
    samples: np.ndarray,
    *,
    target_rms_dbfs: float = -20.0,
    peak_ceiling_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalize RMS while never pushing peaks past the ceiling."""
    centered = remove_dc(samples)
    if len(centered) == 0:
        return centered
    rms = float(np.sqrt(np.mean(np.square(centered, dtype=np.float64))))
    peak = float(np.max(np.abs(centered)))
    if rms <= 1e-9 or peak <= 1e-9:
        return np.zeros_like(centered, dtype=np.float32)
    target_rms = float(10.0 ** (target_rms_dbfs / 20.0))
    peak_ceiling = float(10.0 ** (peak_ceiling_dbfs / 20.0))
    gain = min(target_rms / rms, peak_ceiling / peak)
    return np.ascontiguousarray(np.clip(centered * gain, -1.0, 1.0), dtype=np.float32)


def silence(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    return np.zeros(max(0, round(seconds * sample_rate)), dtype=np.float32)
