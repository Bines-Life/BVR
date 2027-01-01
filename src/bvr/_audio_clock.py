"""将宿主传入的数值规范为 Python 标量，再进行时钟运算和原生调用。"""

from __future__ import annotations

import operator
from math import isfinite
from numbers import Real
from typing import SupportsIndex

import numpy as np


def integer(value: SupportsIndex, name: str) -> int:
    """只接受整数，避免布尔值被当成 0 或 1，也避免截断小数。"""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是整数")  # noqa: TRY004
    try:
        # 0 维整数被掩码遮住后，__index__ 仍能读出底值。仅检查 NumPy
        # 掩码数组，避免在宿主的其他 SupportsIndex 对象上访问私有属性。
        if isinstance(value, np.ma.MaskedArray) and (
            value.ndim != 0 or np.ma.is_masked(value)
        ):
            raise ValueError(f"{name} 必须是有效的整数标量")
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} 必须是整数") from exc


def offset_millis(value: SupportsIndex) -> int:
    offset = integer(value, "offset_ms")
    if offset < 0:
        raise ValueError("offset_ms 必须是非负整数")
    return offset


def finite_real(value: object, name: str) -> float:
    # np.timedelta64(3, "ns") 也实现 Real，float(...) 会丢掉单位变成 3 秒。
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Real
    ):
        raise ValueError(f"{name} 必须是有限实数")  # noqa: TRY004
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须是有限实数") from exc
    if not isfinite(result):
        raise ValueError(f"{name} 必须是有限实数")
    return result


def seconds(value: object, name: str) -> float:
    duration = finite_real(value, name)
    if not isfinite(duration * 16000):
        raise ValueError(f"{name} 超出采样时钟范围")
    return duration


# 固定的 AudioSet 权重在 16 kHz 下需要至少 1360 点才能运行最后一层卷积。
_TAGGER_RATE = 16000
_TAGGER_MIN_SAMPLES = 1360
_TAGGER_MAX_SECONDS = 60


def minimum_tagger_samples(rate: int) -> int:
    """找到经 sherpa-onnx 向上取整到 16 kHz 后仍够一窗的最短输入。"""
    return (_TAGGER_MIN_SAMPLES - 1) * rate // _TAGGER_RATE + 1


def check_tagger_window(size: int, rate: int, name: str = "window_seconds") -> None:
    minimum = minimum_tagger_samples(rate)
    if size < minimum:
        raise ValueError(f"{name} 对 AudioSet 至少需要 {minimum} 个采样（{rate} Hz）")
    if size > _TAGGER_MAX_SECONDS * rate:
        raise ValueError(f"{name} 对 AudioSet 最长为 {_TAGGER_MAX_SECONDS} 秒")


def sample_grid(
    window: float,
    hop: float,
    rate: int,
    *,
    tagger: bool,
    prefix: str = "",
) -> tuple[int, int]:
    """用整数样本划分窗口和步长，防止出现空帧或跨过录音终点。"""
    width = window * rate
    step = hop * rate
    # 自定义分析器可以使用自己的窗口长度，但也要在补零分配之前限制采样数。
    if window < 1 / rate or not width <= _TAGGER_MAX_SECONDS * 768000:
        raise ValueError(f"{prefix}window_seconds 超出采样范围")
    if not isfinite(step) or hop < 1 / rate:
        raise ValueError(f"{prefix}hop_seconds 至少需要一个采样且必须有限")
    size = round(width)
    if tagger:
        check_tagger_window(size, rate, f"{prefix}window_seconds")
    return size, round(step)
