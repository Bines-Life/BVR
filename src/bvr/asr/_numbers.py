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
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} 必须是整数") from exc


def offset_millis(value: SupportsIndex) -> int:
    offset = integer(value, "offset_ms")
    if offset < 0:
        raise ValueError("offset_ms 必须是非负整数")
    return offset


def finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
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
