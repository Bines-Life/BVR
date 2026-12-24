"""音频解码、混单声道、重采样、电平处理与基础测量喵。

所有对外流程都从这里拿到 16 kHz 单声道 float32 PCM；用不上的重活
（比如保留原始采样率的主音频）就交给 ``MasterAudio``，哼。"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import gcd
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import AudioLoadError
from .media_decode import decode_media

# 支持的各种输入形态：路径、字节、已解码对象，或裸的 (数组, 采样率)。
AudioInput = Union[str, Path, bytes, "AudioData", tuple[np.ndarray, int]]


@dataclass(frozen=True)
class AudioData:
    """统一口径的单声道 PCM 及其来源元信息喵。

    ``samples`` 已重采样到 ``sample_rate``；``source_*`` 字段保留来源的
    原始采样率、声道数和时长，方便诊断和生成报告。
    """

    samples: np.ndarray
    sample_rate: int
    source_sample_rate: int
    source_channels: int = 1
    clipping_ratio: float = 0.0
    source_duration_seconds: float | None = None

    @property
    def duration_seconds(self) -> float:
        """返回当前（重采样后）音频的时长，单位秒。"""
        return float(len(self.samples)) / float(self.sample_rate)


@dataclass(frozen=True)
class MasterAudio:
    """按原始采样率和声道布局解码出来的源音频喵。"""

    samples: np.ndarray
    sample_rate: int

    @property
    def channels(self) -> int:
        """声道数，取自二维数组的第二维。"""
        return int(self.samples.shape[1])

    @property
    def frame_count(self) -> int:
        """总采样点数，也就是每个声道的时间轴长度。"""
        return int(self.samples.shape[0])

    @property
    def duration_seconds(self) -> float:
        """按时长返回秒数，帧数除以采样率就行啦。"""
        return self.frame_count / float(self.sample_rate)


def db_from_amplitude(value: float) -> float | None:
    """把线性幅度换算成分贝值；非正数或非有限值返回 ``None``。"""
    if not np.isfinite(value) or value <= 0.0:
        return None
    return float(20.0 * np.log10(value))


def rms_dbfs(samples: np.ndarray) -> float | None:
    """计算均方根电平（dBFS），空数组返回 ``None``。"""
    if len(samples) == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return db_from_amplitude(rms)


def peak_dbfs(samples: np.ndarray) -> float | None:
    """计算峰值电平（dBFS），空数组返回 ``None``。"""
    if len(samples) == 0:
        return None
    return db_from_amplitude(float(np.max(np.abs(samples))))


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """用多相滤波把音频从 ``source_rate`` 重采样到 ``target_rate``喵。

    采样率相同时直接返回（不复制）float32 视图；否则先约分得到整数上/下采样比，
    避免大整数让 ``resample_poly`` 内存炸掉。
    """
    if source_rate == target_rate:
        return samples.astype(np.float32, copy=False)
    divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    result = resample_poly(samples, up, down)
    return np.ascontiguousarray(result, dtype=np.float32)


def _from_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    """先把字节当普通音频交给 soundfile 解，不行再退回 PyAV 容器解码喵。"""
    try:
        data, sample_rate = sf.read(BytesIO(payload), dtype="float32", always_2d=True)
        return data, int(sample_rate)
    except (sf.LibsndfileError, OSError, ValueError):
        try:
            return decode_media(payload)
        except AudioLoadError as decode_error:
            raise AudioLoadError(f"无法解码音频字节：{decode_error}") from decode_error


def _read_file(path: Path) -> tuple[np.ndarray, int]:
    """读取磁盘音频文件：先查存在性，再依次尝试 soundfile 与 PyAV。"""
    if not path.is_file():
        raise AudioLoadError(f"音频文件不存在：{path}")
    try:
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        return data, int(sample_rate)
    except (sf.LibsndfileError, OSError, ValueError):
        try:
            return decode_media(path)
        except AudioLoadError as decode_error:
            raise AudioLoadError(
                f"无法解码音频文件 {path.name}：{decode_error}"
            ) from decode_error


def load_audio(source: AudioInput, *, target_rate: int = 16000) -> AudioData:
    """把任意输入解码成 ``target_rate`` 下的单声道 float32 PCM。

    数组按 ``(samples,)`` 或 ``(samples, channels)`` 解释；裸数组没有可靠的
    采样率，所以调用方应该传 ``(array, rate)``喵。失败时统一抛
    :class:`AudioLoadError`，别指望拿到半截数据啦。
    """
    # 已经是 AudioData：采样率对了就直接复用，否则只重采样并保留来源元信息。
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
            source_duration_seconds=(
                source.duration_seconds
                if source.source_duration_seconds is None
                else source.source_duration_seconds
            ),
        )

    # 没有显式采样率时无法安全假设，直接丢错比瞎猜 16 kHz 强，哼。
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
        data, source_rate = _read_file(path)
    else:
        raise AudioLoadError(f"不支持的音频输入类型：{type(source).__name__}")

    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise AudioLoadError("音频数组必须是 (samples,) 或 (samples, channels)")
    if data.shape[0] == 0:
        raise AudioLoadError("音频为空")

    source_channels = int(data.shape[1])
    # 幅度达到 0.999 的样本算削波，比例用来做音质体检。
    clipping = float(np.mean(np.abs(data) >= 0.999))
    # 用 float64 求均值再降回 float32，减少多声道累加的精度损失。
    mono = np.mean(data, axis=1, dtype=np.float64).astype(np.float32)
    # 坏输入里的 NaN/Inf 先清掉，否则后面一路传播到 embedding 就把人坑了。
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
        source_duration_seconds=len(data) / source_rate,
    )


def load_master_audio(source: AudioInput) -> MasterAudio:
    """尽量不做混单声道和重采样，直接解码出源音频。

    用于时间轴导出这类要按原样保留声道布局的场景。与 :func:`load_audio` 不
    同的是这里会保留多声道二维数组，只做有限性清洗和幅度裁剪喵。
    """
    if isinstance(source, AudioData):
        # AudioData 只存了单声道样本，这里补一个轴凑成 (samples, 1)。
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
        data, sample_rate = _read_file(Path(source).expanduser())
    else:
        raise AudioLoadError(f"不支持的音频输入类型：{type(source).__name__}")
    if data.ndim == 1:
        data = data[:, None]
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    data = np.ascontiguousarray(np.clip(data, -1.0, 1.0), dtype=np.float32)
    return MasterAudio(samples=data, sample_rate=sample_rate)


def remove_dc(samples: np.ndarray) -> np.ndarray:
    """去掉直流分量（减去均值），空数组原样复制返回喵。"""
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
    """把 RMS 拉到目标电平，同时保证峰值不越过天花板喵。

    增益取「达到目标 RMS 所需增益」和「不超峰值上限允许的增益」两者中的较小值，
    所以安静素材会被抬起来，而峰值高的素材宁可不达标也不削波。
    """
    centered = remove_dc(samples)
    if len(centered) == 0:
        return centered
    rms = float(np.sqrt(np.mean(np.square(centered, dtype=np.float64))))
    peak = float(np.max(np.abs(centered)))
    # 近乎全零或纯静音没有可归一化的信号，直接给全零免得除出天文数字。
    if rms <= 1e-9 or peak <= 1e-9:
        return np.zeros_like(centered, dtype=np.float32)
    target_rms = float(10.0 ** (target_rms_dbfs / 20.0))
    peak_ceiling = float(10.0 ** (peak_ceiling_dbfs / 20.0))
    gain = min(target_rms / rms, peak_ceiling / peak)
    return np.ascontiguousarray(np.clip(centered * gain, -1.0, 1.0), dtype=np.float32)


def silence(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    """生成指定时长的全零 float32 单声道数组，负时长按 0 处理喵。"""
    return np.zeros(max(0, round(seconds * sample_rate)), dtype=np.float32)
