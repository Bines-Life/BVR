"""音频解码、混单声道、重采样、电平处理与基础测量喵。

所有对外流程都从这里拿到 16 kHz 单声道 float32 PCM；用不上的重活
（比如保留原始采样率的主音频）就交给 ``MasterAudio``，哼。"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from io import BytesIO
from math import ceil, gcd, nextafter
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import AudioLoadError
from .media_decode import decode_media_channels

# 支持的各种输入形态：路径、字节、已解码对象，或裸的 (数组, 采样率)。
AudioInput = Union[str, Path, bytes, "AudioData", tuple[np.ndarray, int | np.integer]]

# 长音频统计按固定块累计，避免为 float64 中间量再复制整段波形喵。
_STAT_CHUNK_SAMPLES = 262_144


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
    # 仅当整段解码后的左右声道互为相反数且有非零信号时为真。
    inverted_stereo: bool = False

    @property
    def channels(self) -> int:
        """声道数，取自二维数组的第二维。"""
        return int(self.samples.shape[1])

    @property
    def processing_reference(self) -> MasterAudio:
        """严格反相时用左声道视图进行分离和回混，避免把同一信号当成立体声侧差。"""
        if self.inverted_stereo:
            return MasterAudio(self.samples[:, :1], self.sample_rate)
        return self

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


def _rms_and_peak(samples: np.ndarray, *, mean: float = 0.0) -> tuple[float, float]:
    """分块计算（可先去均值）RMS 与峰值，返回 ``(rms, peak)`` 喵。"""
    flat = np.asarray(samples).reshape(-1)
    if len(flat) == 0:
        return 0.0, 0.0
    energy = 0.0
    peak = 0.0
    for start in range(0, len(flat), _STAT_CHUNK_SAMPLES):
        raw = flat[start : start + _STAT_CHUNK_SAMPLES]
        # float64 输入可能与调用方共享内存，减均值不能就地改写。
        chunk = (
            np.subtract(raw, mean, dtype=np.float64)
            if mean != 0.0
            else np.asarray(raw, dtype=np.float64)
        )
        energy += float(np.dot(chunk, chunk))
        chunk_peak = float(np.max(np.abs(chunk)))
        peak = max(peak, chunk_peak)
    return float(np.sqrt(energy / len(flat))), peak


def _chunked_mean(samples: np.ndarray) -> float:
    """分块计算 float64 均值，避免为长音频创建整段浮点临时数组喵。"""
    flat = np.asarray(samples).reshape(-1)
    if len(flat) == 0:
        return 0.0
    total = 0.0
    for start in range(0, len(flat), _STAT_CHUNK_SAMPLES):
        total += float(
            np.sum(flat[start : start + _STAT_CHUNK_SAMPLES], dtype=np.float64)
        )
    return total / len(flat)


def _centered_copy(samples: np.ndarray, mean: float) -> np.ndarray:
    """按给定均值分块去直流，返回与原数组同形状的 float32 副本喵。"""
    source = np.asarray(samples)
    original_shape = source.shape
    flat = source.reshape(-1)
    result = np.empty(len(flat), dtype=np.float32)
    for start in range(0, len(flat), _STAT_CHUNK_SAMPLES):
        end = start + _STAT_CHUNK_SAMPLES
        result[start:end] = np.asarray(flat[start:end], dtype=np.float64) - mean
    return result.reshape(original_shape)


def normalization_parameters(
    samples: np.ndarray,
    *,
    target_rms_dbfs: float = -20.0,
    peak_ceiling_dbfs: float = -1.0,
) -> tuple[float, float, bool]:
    """返回去直流均值、归一化增益和是否静音，供分块或逐窗归一化复用喵。"""
    flat = np.asarray(samples).reshape(-1)
    if len(flat) == 0:
        return 0.0, 1.0, True
    mean = _chunked_mean(flat)
    rms, peak = _rms_and_peak(flat, mean=mean)
    if rms <= 1e-9 or peak <= 1e-9:
        return mean, 1.0, True
    target_rms = float(10.0 ** (target_rms_dbfs / 20.0))
    peak_ceiling = float(10.0 ** (peak_ceiling_dbfs / 20.0))
    return mean, min(target_rms / rms, peak_ceiling / peak), False


def rms_dbfs(samples: np.ndarray) -> float | None:
    """计算均方根电平（dBFS），空数组返回 ``None``。"""
    if len(samples) == 0:
        return None
    rms, _ = _rms_and_peak(samples)
    return db_from_amplitude(rms)


def peak_dbfs(samples: np.ndarray) -> float | None:
    """计算峰值电平（dBFS），空数组返回 ``None``。"""
    if len(samples) == 0:
        return None
    _, peak = _rms_and_peak(samples)
    return db_from_amplitude(peak)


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


def _polarity_dtype(stream: sf.SoundFile) -> str:
    # 32 位 PCM 和双精度浮点音频先转 float32 可能抹掉声道间的最低位差异。
    if stream.channels == 2 and stream.subtype in ("PCM_32", "DOUBLE"):
        return "float64"
    return "float32"


def _read_soundfile(source: Path | BytesIO) -> tuple[np.ndarray, int, bool | None]:
    with sf.SoundFile(source) as stream:
        rate = int(stream.samplerate)
        if _polarity_dtype(stream) == "float32":
            return stream.read(dtype="float32", always_2d=True), rate, None

        # 高精度立体声也只保留一份完整的 float32 解码。反相判定一旦失败，
        # 后续数据直接读入目标数组，既不回读也不额外分配整段 float64。
        data = np.empty((stream.frames, 2), dtype=np.float32)
        offset = 0

        def chunks() -> Iterator[np.ndarray]:
            nonlocal offset
            while offset < len(data):
                chunk = stream.read(
                    _STAT_CHUNK_SAMPLES, dtype="float64", always_2d=True
                )
                if not len(chunk):
                    break
                with np.errstate(over="ignore"):
                    data[offset : offset + len(chunk)] = chunk
                offset += len(chunk)
                yield chunk

        inverted = _inverted_stereo(chunks())
        if offset < len(data):
            offset += len(stream.read(out=data[offset:]))
        return data[:offset], rate, inverted


def _from_bytes(payload: bytes) -> tuple[np.ndarray, int, bool | None]:
    """先把字节当普通音频交给 soundfile 解，不行再退回 PyAV 容器解码喵。"""
    try:
        return _read_soundfile(BytesIO(payload))
    except (sf.LibsndfileError, OSError, ValueError):
        try:
            return decode_media_channels(payload)
        except AudioLoadError as decode_error:
            raise AudioLoadError(f"无法解码音频字节：{decode_error}") from decode_error


def _read_file(path: Path) -> tuple[np.ndarray, int, bool | None]:
    """读取磁盘音频文件：先查存在性，再依次尝试 soundfile 与 PyAV。"""
    if not path.is_file():
        raise AudioLoadError(f"音频文件不存在：{path}")
    try:
        return _read_soundfile(path)
    except (sf.LibsndfileError, OSError, ValueError):
        try:
            return decode_media_channels(path)
        except AudioLoadError as decode_error:
            raise AudioLoadError(
                f"无法解码音频文件 {path.name}：{decode_error}"
            ) from decode_error


def _integer(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, np.integer) and value.dtype.kind in "iu"
    )


def _sample_rate(rate: int | np.integer) -> int:
    # 极小采样率会放大分析数组，极大互质采样率会让多相滤波器过大。
    if not _integer(rate) or not 1000 <= rate <= 768000:
        raise AudioLoadError("音频采样率必须是 1000 至 768000 Hz 的整数")
    return int(rate)


def _validate_preprocessed(source: AudioData, data: np.ndarray, rate: int) -> None:
    """复用预处理波形前检查样本与来源信息，避免错误时间戳或非有限值进入模型。"""
    original_rate = _sample_rate(source.source_sample_rate)
    if not _integer(source.source_channels) or source.source_channels < 1:
        raise AudioLoadError("AudioData 来源声道数必须是正整数")
    clipping = source.clipping_ratio
    if not (
        (_integer(clipping) or isinstance(clipping, (float, np.floating)))
        and 0 <= clipping <= 1
    ):
        raise AudioLoadError("AudioData 削波比例必须是 0 至 1 的数值")
    duration = source.source_duration_seconds
    if duration is not None:
        actual = len(data) / rate
        # 容纳原始和当前采样点取整，以及宿主毫秒时间轴的舍入误差。
        tolerance = 1 / original_rate + 1 / rate + 0.001
        if not (
            (_integer(duration) or isinstance(duration, (float, np.floating)))
            and duration > 0
            and actual - tolerance <= duration <= actual + tolerance
        ):
            raise AudioLoadError("AudioData 来源时长必须为正且与样本时长一致")
    _require_finite(data)


def _require_finite(data: np.ndarray) -> None:
    for start in range(0, len(data), _STAT_CHUNK_SAMPLES):
        if not np.isfinite(data[start : start + _STAT_CHUNK_SAMPLES]).all():
            raise AudioLoadError("AudioData 含有非有限采样")


def _signed_pcm(chunk: np.ndarray) -> np.ndarray:
    if chunk.dtype.kind != "u":
        return chunk
    # 偏移二进制翻转最高位得到补码，在整数域居中，保留 uint64 的低位。
    scale = 1 << (8 * chunk.itemsize - 1)
    return np.bitwise_xor(chunk, chunk.dtype.type(scale), dtype=chunk.dtype.type).view(
        f"i{chunk.itemsize}"
    )


def _inverted_stereo(chunks: Iterable[np.ndarray]) -> bool:
    """整段逐样本验证双声道反相。无声、坏值或任一差异都保留算术平均。"""
    nonzero = False
    for chunk in chunks:
        if chunk.shape[1] != 2 or chunk.dtype.kind not in "fiu":
            return False
        pair = _signed_pcm(chunk)
        left, right = pair[:, 0], pair[:, 1]
        if pair.dtype.kind == "i":
            # 补码最小值没有可表示的正数，直接取负会溢出为其自身。
            if np.any(left == np.iinfo(pair.dtype).min):
                return False
        elif not np.isfinite(left).all() or np.any(
            abs(left) > np.finfo(np.float32).max
        ):
            return False
        if not np.array_equal(-left, right):
            return False
        nonzero |= bool(np.any(left.astype(np.float32, copy=False)))
    return nonzero


def _pcm_float32(data: np.ndarray) -> np.ndarray:
    """按数组数据类型的满量程解释整数 PCM，保留浮点超幅供下混使用。"""
    if data.dtype.kind == "f":
        return np.asarray(data, dtype=np.float32)
    if data.dtype.kind not in "iu":
        raise AudioLoadError("PCM 采样必须是浮点数或整数")
    scale = 1 << (8 * data.itemsize - 1)
    result = np.empty(data.shape, dtype=np.float32)
    for start in range(0, len(data), _STAT_CHUNK_SAMPLES):
        end = start + _STAT_CHUNK_SAMPLES
        chunk = _signed_pcm(data[start:end])
        np.multiply(chunk, 1.0 / scale, out=result[start:end], dtype=np.float32)
    return result


def _decode_channels(source: AudioInput) -> tuple[np.ndarray, int, bool]:
    """统一取得未裁剪的 (frames, channels) PCM。"""
    inverted = None
    rate: int | np.integer
    if isinstance(source, AudioData):
        data, rate = source.samples, source.sample_rate
        if not (
            isinstance(data, np.ndarray) and data.ndim == 1 and data.dtype.kind == "f"
        ):
            raise AudioLoadError("AudioData 必须包含一维浮点采样")
    elif (
        isinstance(source, tuple)
        and len(source) == 2
        and isinstance(source[0], np.ndarray)
    ):
        data, rate = source
    elif isinstance(source, np.ndarray):
        raise AudioLoadError("直接传入数组时必须同时提供采样率：(samples, sample_rate)")
    elif isinstance(source, bytes):
        data, rate, inverted = _from_bytes(source)
    elif isinstance(source, (str, Path)):
        data, rate, inverted = _read_file(Path(source).expanduser())
    else:
        raise AudioLoadError(f"不支持的音频输入类型：{type(source).__name__}")

    rate = _sample_rate(rate)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] == 0:
        raise AudioLoadError(
            "音频数组必须是 (samples,) 或 (samples, channels)，至少一个声道"
        )
    if data.shape[0] == 0:
        raise AudioLoadError("音频为空")
    if inverted is None:
        inverted = data.shape[1] == 2 and _inverted_stereo(
            data[i : i + _STAT_CHUNK_SAMPLES]
            for i in range(0, len(data), _STAT_CHUNK_SAMPLES)
        )
    with np.errstate(over="ignore"):
        data = _pcm_float32(data)
    if isinstance(source, AudioData):
        _validate_preprocessed(source, data, rate)
    return data, rate, inverted


def load_audio(source: AudioInput, *, target_rate: int = 16000) -> AudioData:
    """把任意输入解码成 ``target_rate`` 下的单声道 float32 PCM。

    数组按 ``(samples,)`` 或 ``(samples, channels)`` 解释；裸数组没有可靠的
    采样率，所以调用方应该传 ``(array, rate)``喵。失败时统一抛
    :class:`AudioLoadError`，别指望拿到半截数据啦。
    """
    return _analysis(source, *_decode_channels(source), target_rate=target_rate)


def _analysis(
    source: AudioInput,
    data: np.ndarray,
    source_rate: int,
    inverted: bool,
    *,
    target_rate: int,
) -> AudioData:
    target_rate = _sample_rate(target_rate)
    if isinstance(source, AudioData):
        # 已预处理的单声道 PCM 保留原始来源和时长记录。
        if source_rate == target_rate and source.samples.dtype == np.float32:
            return source
        duration = source.source_duration_seconds
        samples = _resample(data[:, 0], source_rate, target_rate)
        if source_rate != target_rate:
            _require_finite(samples)
            if duration is not None:
                # 多次重采样向上取整不能逐次延长录音。以原始时长为准，
                # 忽略浮点乘法恰好比整数帧多一个 ULP 的误差。
                frames = max(1, ceil(nextafter(float(duration) * target_rate, 0.0)))
                if len(samples) < frames:
                    samples = np.pad(samples, (0, frames - len(samples)))
                else:
                    samples = samples[:frames]
        return AudioData(
            samples=samples,
            sample_rate=target_rate,
            source_sample_rate=source.source_sample_rate,
            source_channels=source.source_channels,
            clipping_ratio=source.clipping_ratio,
            source_duration_seconds=source.duration_seconds
            if duration is None
            else duration,
        )

    return _analyze_pcm(data, source_rate, target_rate, inverted=inverted)


def _analyze_pcm(
    data: np.ndarray, source_rate: int, target_rate: int, *, inverted: bool
) -> AudioData:
    """使用整段录音确定的下混方式，完整读取和稀疏读取共享这一处理。"""
    source_channels = int(data.shape[1])
    # 分块统计削波比例、混单声道和清洗，长音频不必为中间结果再复制整段数据喵。
    clipping_samples = 0
    mono = np.empty(len(data), dtype=np.float32)
    for start in range(0, len(data), _STAT_CHUNK_SAMPLES):
        end = min(len(data), start + _STAT_CHUNK_SAMPLES)
        chunk = data[start:end]
        clipping_samples += int(np.count_nonzero(np.abs(chunk) >= 0.999))
        mono_chunk = mono[start:end]
        mono_chunk[:] = (
            chunk[:, 0] if inverted else np.mean(chunk, axis=1, dtype=np.float64)
        )
        if not np.all(np.isfinite(mono_chunk)):
            np.nan_to_num(
                mono_chunk,
                copy=False,
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
        np.clip(mono_chunk, -1.0, 1.0, out=mono_chunk)
    clipping = float(clipping_samples / data.size) if data.size else 0.0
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


def load_master_audio(source: AudioInput, *, clip: bool = True) -> MasterAudio:
    """尽量不做混单声道和重采样，直接解码出源音频。

    用于时间轴导出这类要按原样保留声道布局的场景。与 :func:`load_audio` 不
    同的是这里会保留多声道二维数组，只做有限性清洗和幅度裁剪喵。
    """
    return _master(*_decode_channels(source), clip=clip)


def _master(
    data: np.ndarray, sample_rate: int, inverted: bool, *, clip: bool
) -> MasterAudio:
    # 只复制一份 float32 主音频，再分块清理坏值和削波，避免整段布尔掩码和额外副本喵。
    cleaned = np.array(data, dtype=np.float32, order="C", copy=True)
    for start in range(0, len(cleaned), _STAT_CHUNK_SAMPLES):
        end = min(len(cleaned), start + _STAT_CHUNK_SAMPLES)
        chunk = cleaned[start:end]
        if not np.all(np.isfinite(chunk)):
            np.nan_to_num(
                chunk,
                copy=False,
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
        # Independent FLOAT stems can exceed full scale individually and cancel in the remix.
        if clip:
            np.clip(chunk, -1.0, 1.0, out=chunk)
    return MasterAudio(
        samples=cleaned, sample_rate=sample_rate, inverted_stereo=inverted
    )


def load_audio_pair(
    source: AudioInput, *, target_rate: int = 16000
) -> tuple[MasterAudio, AudioData]:
    """Decode a container once, then build the master and analysis from the *raw* samples.

    Downmixing the already clipped master is not equivalent for float input with overshoot.
    """
    data, rate, inverted = _decode_channels(source)
    analysis = _analysis(source, data, rate, inverted, target_rate=target_rate)
    return _master(data, rate, inverted, clip=True), analysis


def levels_dbfs(samples: np.ndarray) -> tuple[float | None, float | None]:
    """RMS and peak in a single bounded scan."""
    rms, peak = _rms_and_peak(samples)
    return db_from_amplitude(rms), db_from_amplitude(peak)


def remove_dc(samples: np.ndarray) -> np.ndarray:
    """去掉直流分量（减去均值），空数组原样复制返回喵。"""
    source = np.asarray(samples)
    flat = source.reshape(-1)
    if len(flat) == 0:
        return np.asarray(source, dtype=np.float32).reshape(source.shape).copy()
    return _centered_copy(source, _chunked_mean(flat))


def normalize_level_with_gain(
    samples: np.ndarray,
    *,
    target_rms_dbfs: float = -20.0,
    peak_ceiling_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """归一化电平并同时返回实际应用增益，统计过程不生成整段 float64 副本喵。"""
    source = np.asarray(samples)
    mean, gain, silent = normalization_parameters(
        source,
        target_rms_dbfs=target_rms_dbfs,
        peak_ceiling_dbfs=peak_ceiling_dbfs,
    )
    centered = _centered_copy(source, mean)
    if len(centered) == 0:
        return centered, 1.0
    # 近乎全零或纯静音没有可归一化的信号，直接给全零免得除出天文数字。
    if silent:
        return np.zeros_like(centered, dtype=np.float32), 1.0
    np.multiply(centered, gain, out=centered)
    np.clip(centered, -1.0, 1.0, out=centered)
    return centered, float(gain)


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
    normalized, _ = normalize_level_with_gain(
        samples,
        target_rms_dbfs=target_rms_dbfs,
        peak_ceiling_dbfs=peak_ceiling_dbfs,
    )
    return normalized


def silence(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    """生成指定时长的全零 float32 单声道数组，负时长按 0 处理喵。"""
    return np.zeros(max(0, round(seconds * sample_rate)), dtype=np.float32)
