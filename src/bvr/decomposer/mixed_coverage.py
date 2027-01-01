"""逐窗核验被拆成两人的原轨。仅可沿新增轨已存在的独立高频补足轻音。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..separation.wideband import WidebandSeparator
from .band_coverage import band_signals
from .protected_anchor import smooth_protection
from .recursive_four import cached_estimate
from .shift_consensus import one_dominant_stream

PAIR_CHECKED = "mono:pair_isolation_checked"
RESTORED_BAND = "mono:restored_upper_band"


def _windows(data: np.ndarray, width: int) -> np.ndarray:
    """最后一维的所有完整窗，含两端。调用方限制最长 8 秒。"""
    cumulative = np.cumsum(np.pad(data, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
    return cumulative[:, width:] - cumulative[:, :-width]


def _rival(
    target: np.ndarray, prior: np.ndarray, a: np.ndarray, b: np.ndarray, rate: int
) -> bool:
    """两次读数都带有同一额外声音，且其同向信号变强时，不能接管。"""
    delta = target - prior
    products = np.stack(
        (target**2, a**2, b**2, a * b, a * target, b * target, delta * a, delta * b)
    )
    for seconds, floor in ((0.08, 0.13), (0.01, 0.5)):
        power, p, q, dot, first, second, change_a, change_b = _windows(
            products, round(seconds * rate)
        )
        # 与活动检查相同的相对功率。瞬态窗仅在次槽实际取走一半声音时否决。
        if np.any(
            (power > 0.01 * power.max())
            & (dot > 0.70 * np.sqrt(np.maximum(p, 0) * np.maximum(q, 0)))
            & (np.minimum(first, second) > floor * power)
            # 若两次观测都确认已有串音在变弱，仍可使用新轨。
            & (np.maximum(change_a, change_b) > 0)
        ):
            return True
    return False


def single_voice(
    pair: WidebandSeparator, audio: np.ndarray, prior: np.ndarray, rate: int
) -> np.ndarray | None:
    """在两个独立起点复核单人归属，返回主声部供跨轨覆盖复核。"""
    y = audio.astype(np.float64)
    views = []
    for offset in (0, round(rate * 0.8)):
        padded = np.pad(audio, (offset, offset // 2))
        raw = cached_estimate(pair, padded, 2)
        if raw is None:
            return None
        view = raw[:, offset : offset + len(y)].astype(np.float64)
        if np.linalg.norm(view.sum(0) - y) > 0.20 * np.linalg.norm(y - y.mean()):
            return None
        views.append(view[np.argsort(-np.linalg.norm(view, axis=1))])
    if not one_dominant_stream(views, y) or _rival(
        y, prior, views[0][1], views[1][1], rate
    ):
        return None
    return (views[0][0] + views[1][0]) * 0.5


def _needed(
    data: np.ndarray, i: int, width: int, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """计算未被解释的窗口和需保留的物理同向分量。"""
    source = data[1 + i]
    projection = _windows(data * source, width)
    energy = projection[1 + i]
    heard = np.clip(projection[0], 0, energy)
    # 旧估计可能凭空产生两条相互抵消的声音。仅在混音中同向分量也低于
    # -40 dB 且另一路旧估计至少抵消一半时，跳过这种无物理支持的片段。
    cancelled = -np.minimum(projection[1:4], 0).sum(0)
    active = (energy > floor) & ((heard > floor) | (cancelled < 0.5 * energy))
    credit = projection[4:8].copy()
    if len(data) > 8:
        # 交给原先其他说话人的成分，还须被双路复核的主声部确认。
        for j in range(3):
            if j != i:
                credit[j] = np.minimum(credit[j], projection[8 + j])
    total = np.maximum(credit, 0).sum(0)
    return active & (total < 0.5 * heard), heard


def _isolated(
    high: np.ndarray, width: int, active: np.ndarray, demand: np.ndarray
) -> bool:
    """欠幅窗与实际改动的过渡区均要复核。不能在竞争者进入时继续明显放大。"""
    mix, target = high[0], high[7]
    reference, source, others, dot = _windows(
        np.stack((mix**2, target**2, (high[4:7] ** 2).sum(0), mix * target)), width
    )[:, active]
    return bool(
        np.all(source > 0)
        and np.all(reference > 0)
        and np.all(dot >= demand * source)
        and np.all(dot >= 0.955 * np.sqrt(source * reference))
        and np.all(others <= 0.13**2 * source)
    )


def _upper_gain(
    high: np.ndarray, i: int, width: int, lost: np.ndarray, heard: np.ndarray
) -> np.ndarray | None:
    """全部损失都来自新增轨的同一方向。不得合成新内容、翻相或放大超过一倍。"""
    target = high[7]
    voice = _windows(high[1 + i : 2 + i] * target, width)[0, lost]
    if np.any(voice <= 0):
        return None
    gain = 0.55 * heard[lost] / voice
    if np.any(gain > 2) or not _isolated(high, width, lost, gain):
        return None
    starts = np.zeros(len(target))
    starts[np.flatnonzero(lost)] = gain - 1
    return maximum_filter1d(starts, width, origin=(width - 1) // 2, mode="constant")


def protect_mixed(
    mix: np.ndarray,
    before: np.ndarray,
    proposal: np.ndarray,
    anchor: int,
    *,
    rate: int,
    fade_ms: float,
    witnesses: np.ndarray | None = None,
) -> np.ndarray | None:
    """初检只允许补回第四轨上沿高频。带有独立双路证据的复检不得再改声音。"""
    # 行序固定为混音、原三人、拟交付四人，复检再附四条独立主槽。
    data = np.vstack((mix, before, proposal)).astype(np.float64)
    if witnesses is not None:
        data = np.vstack((data, witnesses))
    low, high = band_signals(data, rate)
    weights = np.zeros(len(mix))
    for i in range(3):
        if i == anchor:
            continue
        for width in (round(rate * 0.01), round(rate * 0.08)):
            floor = 1e-4 * _windows(data[1 + i : 2 + i] ** 2, width).max()
            for band in (data, low, high):
                lost, heard = _needed(band, i, width, floor)
                if not lost.any():
                    continue
                if witnesses is not None or band is not high:
                    return None
                extra = _upper_gain(high, i, width, lost, heard)
                if extra is None:
                    return None
                np.maximum(weights, extra, out=weights)
    y = proposal[3]
    if not weights.any():
        return y
    fade = round(min(fade_ms, 80.0) * rate / 1000)
    boost = np.where(y != 0, smooth_protection(weights, fade) * high[7], 0.0)
    for width in (round(rate * 0.01), round(rate * 0.08)):
        power, delta, dot = _windows(
            np.stack([high[7] ** 2, boost**2, boost * high[7]]), width
        )
        active = delta > 1e-4 * power.max()
        if np.any(power[active] <= 0) or not _isolated(
            high, width, active, 1 + dot[active] / power[active]
        ):
            return None
    return (y + boost).astype(np.float32)
