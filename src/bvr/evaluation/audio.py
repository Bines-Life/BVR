"""Audio helpers for reproducible SNR and reverberation evaluation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from ..errors import AudioLoadError


def mix_at_snr(
    source: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mixture, scaled_second_source)`` without changing target duration."""
    first = np.asarray(source, dtype=np.float64).reshape(-1)
    second = np.asarray(noise, dtype=np.float64).reshape(-1)
    length = min(len(first), len(second))
    if length == 0:
        raise ValueError("无法混合空音频")
    first = first[:length]
    second = second[:length]
    first_power = float(np.mean(first**2))
    second_power = float(np.mean(second**2))
    if second_power <= 1e-14:
        raise ValueError("第二段音频能量为零")
    scale = math.sqrt(first_power / (second_power * (10.0 ** (snr_db / 10.0))))
    scaled = second * scale
    return (first + scaled).astype(np.float32), scaled.astype(np.float32)


_ROOM_RESPONSE_SUFFIXES = {".wav", ".flac", ".ogg"}


def discover_room_responses(directory: Path | str) -> tuple[Path, ...]:
    """Return supported room impulse responses in deterministic filename order."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise ValueError(f"房间响应目录不存在：{root}")
    paths = tuple(
        sorted(
            (
                item
                for item in root.iterdir()
                if item.is_file() and item.suffix.casefold() in _ROOM_RESPONSE_SUFFIXES
            ),
            key=lambda item: item.name,
        )
    )
    if not paths:
        raise ValueError(f"房间响应目录没有 WAV/FLAC/OGG 文件：{root}")
    return paths


def load_room_response(
    path: Path | str,
    *,
    sample_rate: int = 16000,
    channel: int = 0,
) -> np.ndarray:
    """Load one RIR channel at unit RMS for reproducible reverberation tests.

    Multi-channel RIRs are not downmixed: the selected channel represents one
    microphone. Resampling uses polyphase filtering, matching BVR's audio path.
    """
    source = Path(path).expanduser()
    if sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    try:
        data, source_rate = sf.read(source, dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioLoadError(f"无法解码房间响应：{source}") from exc
    if data.shape[0] == 0:
        raise ValueError(f"房间响应为空：{source}")
    if channel < 0 or channel >= data.shape[1]:
        raise ValueError(
            f"房间响应声道 {channel} 超出范围（共 {data.shape[1]} 个声道）"
        )
    response = np.asarray(data[:, channel], dtype=np.float64)
    if not np.all(np.isfinite(response)):
        raise ValueError(f"房间响应包含非有限值：{source}")
    response -= float(np.mean(response))
    if source_rate != sample_rate:
        divisor = math.gcd(int(source_rate), int(sample_rate))
        response = np.asarray(
            resample_poly(
                response,
                int(sample_rate) // divisor,
                int(source_rate) // divisor,
            ),
            dtype=np.float64,
        )
    rms = float(np.sqrt(np.mean(np.square(response))))
    if rms <= 1e-8:
        raise ValueError(f"房间响应能量为零：{source}")
    return np.ascontiguousarray(response / rms, dtype=np.float32)


def apply_room_response(samples: np.ndarray, room_response: np.ndarray) -> np.ndarray:
    """Convolve mono audio with an RIR, retaining the full reverberation tail."""
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    response = np.asarray(room_response, dtype=np.float64).reshape(-1)
    if len(audio) == 0 or len(response) == 0:
        raise ValueError("音频和房间响应都不能为空")
    if not np.all(np.isfinite(audio)) or not np.all(np.isfinite(response)):
        raise ValueError("音频和房间响应都必须只包含有限值")
    if float(np.dot(response, response)) <= 1e-12:
        raise ValueError("房间响应能量为零")
    wet = fftconvolve(audio, response, mode="full")
    return np.ascontiguousarray(wet, dtype=np.float32)
