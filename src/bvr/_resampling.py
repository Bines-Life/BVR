"""按源采样时钟重采样。大互质比只分配固定大小的滤波器和工作块。"""

from __future__ import annotations

from collections.abc import Iterator
from math import gcd

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import resample_poly
from scipy.special import i0

from .errors import AudioLoadError

# SciPy 默认 FIR 有 20 * max(up, down) + 1 项。常见采样率均沿用原滤波器。
_MAX_FACTOR = 16384
_BLOCK = 131072


def _short(samples: np.ndarray, output: np.ndarray, up: int, down: int) -> None:
    """输入比一个相位周期短得多时，直接在真实输出时刻求同宽 Kaiser 窗。"""
    scale = max(up, down)
    radius = (10 * scale + up - 1) // up
    width = radius * 2 + 1
    windows = sliding_window_view(np.pad(samples, radius), width)
    offsets = np.arange(-radius, radius + 1) * up
    # 一个块最多计算约 64k 个系数，即使是 768 kHz 到 1 kHz 的极端比例。
    block = max(1, 65536 // width)
    for start in range(0, len(output), block):
        stop = min(len(output), start + block)
        index, phase = np.divmod(np.arange(start, stop) * down, up)
        t = (offsets - phase[:, None]) / scale
        window = i0(5 * np.sqrt(np.maximum(0.0, 1 - (t / 10) ** 2))) / i0(5.0)
        taps = (up / scale) * np.sinc(t) * window
        taps[np.abs(t) > 10] = 0
        output[start:stop] = np.einsum("ij,ij->i", windows[index], taps)


def _blocks(
    samples: np.ndarray, block: int, lead: int, tail: int
) -> Iterator[np.ndarray]:
    for i in range(0, lead, block):
        yield np.zeros(min(block, lead - i), dtype=samples.dtype)
    for i in range(0, len(samples), block):
        yield samples[i : i + block]
    yield np.zeros(tail, dtype=samples.dtype)


def _convert(
    samples: np.ndarray,
    output: np.ndarray,
    source_rate: int,
    target_rate: int,
    up: int,
    down: int,
    *,
    tagger: bool,
) -> None:
    """逐块写入最终缓冲区，声道之间不做混合，绝对采样时钟不在块间重置。"""
    try:
        import av
    except (ImportError, OSError) as exc:  # pragma: no cover
        raise AudioLoadError("此采样率需要 PyAV 重采样") from exc

    # 保留标签器原先的滤波与边缘约定。其他路径必须防止 swresample 在
    # 左端镜像样本，预置一个完整的有理相位周期，输出端精确跳过 up 个点。
    phases = "5" if source_rate >= 8 * target_rate else "9"
    options = {"phase_shift": phases, "linear_interp": "1"}
    if tagger:
        lead, skip, tail = 0, 0, (down + up - 1) // up
    else:
        options.update(filter_size="20", cutoff="1", kaiser_beta="5")
        lead, skip = down, up
        tail = (24 * max(up, down) + up - 1) // up + 2

    # 同时限制输入与输出数量，避免高倍升采样时一次生成数千万点。
    block = min(_BLOCK, _BLOCK * down // up)
    fmt = "dbl" if output.dtype == np.float64 else "flt"
    position = -skip
    try:
        converter = av.AudioResampler(
            format=fmt, layout="mono", rate=target_rate, threads=1, options=options
        )

        def frames() -> Iterator[av.AudioFrame]:
            for piece in _blocks(samples, block, lead, tail):
                data = np.ascontiguousarray(piece, dtype=output.dtype)
                frame = av.AudioFrame.from_ndarray(
                    data[None], format=fmt, layout="mono"
                )
                frame.sample_rate = source_rate
                yield from converter.resample(frame)
            yield from converter.resample(None)

        for frame in frames():
            stop = position + frame.samples
            lo, hi = max(0, position), min(stop, len(output))
            if lo < hi:
                output[lo:hi] = frame.to_ndarray()[0, lo - position : hi - position]
            position = stop
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise AudioLoadError("音频重采样失败") from exc
    if position < len(output):
        raise AudioLoadError("音频重采样结果不完整")


def resample(
    samples: np.ndarray, source_rate: int, target_rate: int, *, tagger: bool = False
) -> np.ndarray:
    """按第 0 轴转换，输出帧数严格等于向上取整的真实时长。"""
    source_rate, target_rate = int(source_rate), int(target_rate)
    if source_rate == target_rate:
        return samples
    divisor = gcd(source_rate, target_rate)
    up, down = target_rate // divisor, source_rate // divisor
    if max(up, down) <= _MAX_FACTOR:
        return resample_poly(samples, up, down)
    if not (1000 <= source_rate <= 768000 and 1000 <= target_rate <= 768000):
        raise AudioLoadError("音频采样率必须为 1000 至 768000 Hz 的整数")
    length = (len(samples) * up + down - 1) // down
    dtype = np.float64 if samples.dtype == np.float64 and not tagger else np.float32
    output = np.empty((length, *samples.shape[1:]), dtype=dtype)
    if not length:
        return output
    for channel in np.ndindex(samples.shape[1:]):
        index = (slice(None), *channel)
        # 最长不足 1/16 秒，避免为几个采样点生成接近一秒的静音前缀。
        if len(samples) * 16 < down and not tagger:
            _short(samples[index], output[index], up, down)
        else:
            _convert(
                samples[index],
                output[index],
                source_rate,
                target_rate,
                up,
                down,
                tagger=tagger,
            )
    return output
