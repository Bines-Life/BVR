"""可复现 SNR 混合与混响评测用的音频辅助函数喵。

混合、RIR 发现/加载和卷积都在这里，杂鱼主人别自己去拼那些半吊子实现啦。
"""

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
    """把 `source` 与 `noise` 按给定 `snr_db` 混合，返回 `(mixture, scaled_second_source)`，目标时长不变喵。

    两段先截到较短的那个长度；`noise` 能量为零时直接抛 `ValueError`，静音可没法定标呢。
    """
    first = np.asarray(source, dtype=np.float64).reshape(-1)
    second = np.asarray(noise, dtype=np.float64).reshape(-1)
    # 统一按较短长度截断，保证 mixture 与 scaled 逐样本对齐
    length = min(len(first), len(second))
    if length == 0:
        raise ValueError("无法混合空音频")
    first = first[:length]
    second = second[:length]
    first_power = float(np.mean(first**2))
    second_power = float(np.mean(second**2))
    # 阈值 1e-14：几乎为零的噪声功率一除就爆，这里直接判死
    if second_power <= 1e-14:
        raise ValueError("第二段音频能量为零")
    # 目标是让 scaled 的功率等于 first_power / 10^(snr/10)
    scale = math.sqrt(first_power / (second_power * (10.0 ** (snr_db / 10.0))))
    scaled = second * scale
    return (first + scaled).astype(np.float32), scaled.astype(np.float32)


# 支持的房间响应扩展名，统一小写后再比较，免得大小写坑人
_ROOM_RESPONSE_SUFFIXES = {".wav", ".flac", ".ogg"}


def discover_room_responses(directory: Path | str) -> tuple[Path, ...]:
    """扫描 `directory` 下的房间响应文件，按文件名排序返回 tuple，顺序保证可复现喵。"""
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
    """以单位 RMS 加载单个 RIR 声道，专供可复现的混响测试使用。

    多声道 RIR 不做 downmix，选中的 `channel` 就代表一支麦克风。重采样走
    polyphase 滤波，和 BVR 自己的音频链路保持一致喵。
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
    # 去直流，避免把偏置当成能量卷进混响尾巴
    response -= float(np.mean(response))
    if source_rate != sample_rate:
        # 用最大公约数约简，把重采样比压到最简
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
    # RMS 低于 1e-8 视为静音，归一化只会把噪声放大
    if rms <= 1e-8:
        raise ValueError(f"房间响应能量为零：{source}")
    return np.ascontiguousarray(response / rms, dtype=np.float32)


def apply_room_response(samples: np.ndarray, room_response: np.ndarray) -> np.ndarray:
    """把单声道音频与 RIR 做卷积，保留完整的混响尾巴喵。"""
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    response = np.asarray(room_response, dtype=np.float64).reshape(-1)
    if len(audio) == 0 or len(response) == 0:
        raise ValueError("音频和房间响应都不能为空")
    if not np.all(np.isfinite(audio)) or not np.all(np.isfinite(response)):
        raise ValueError("音频和房间响应都必须只包含有限值")
    # 能量阈值 1e-12，接近零的响应卷出来全是数值噪声
    if float(np.dot(response, response)) <= 1e-12:
        raise ValueError("房间响应能量为零")
    # mode="full" 才会保留尾部混响，别改成 same 哦
    wet = fftconvolve(audio, response, mode="full")
    return np.ascontiguousarray(wet, dtype=np.float32)
