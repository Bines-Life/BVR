"""逐窗核验被拆成两人的原轨。仅可沿新增轨已存在的独立高频补足轻音。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..separation.wideband import WidebandSeparator
from .band_coverage import band_signals
from .protected_anchor import smooth_protection
from .recursive_four import cached_estimate
from .shift_consensus import one_dominant_stream
from .subset_progress import Pulse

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
    pair: WidebandSeparator,
    audio: np.ndarray,
    prior: np.ndarray,
    rate: int,
    *,
    pulse: Pulse | None = None,
) -> np.ndarray | None:
    """在两个独立起点复核单人归属，返回主声部供跨轨覆盖复核。"""
    y = audio.astype(np.float64)
    views = []
    for offset in (0, round(rate * 0.8)):
        padded = np.pad(audio, (offset, offset // 2))
        if pulse is not None:
            pulse("正在用本地双路模型复核四人候选的单人语音")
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


def _moved(
    data: np.ndarray,
    i: int,
    rivals: list[int],
    width: int,
    floor: float,
    projection: np.ndarray,
) -> bool:
    """只作否决。检查强势第四人是否掩盖了原说话人的移轨。"""
    # 每窗从旧轨中减去与第四人同向的投影。直接算余量与各轨的
    # 内积，避免生成所有重叠窗的副本。此余量不能再给任何人计分。
    extra = _windows(data[:8] * data[7], width)
    inverse = np.divide(
        1.0,
        extra[7],
        out=np.zeros_like(extra[7]),
        where=extra[7] > 1e-12,
    )
    gain = np.maximum(projection[7], 0) * inverse
    dot = projection[:8] - gain * extra
    power = dot[i + 1]
    # 余量在混音中可闻，现在本人连半幅也没有保住。
    exclusive = np.abs(dot[1:4][rivals]).max(0) < 0.13 * power
    missing = (power > floor) & (dot[0] > 0.5 * power) & (dot[4 + i] < 0.5 * power)
    for j in rivals:
        change = dot[4 + j] - dot[1 + j]
        # 竞争者实际取走过半，超出部分达到同一能量下限，且增加的
        # 波形与余量的相似度达到递归三人子集末轮的要求。
        moved = (
            missing
            & (np.abs(dot[1 + j]) < power)
            & (change > 0.5 * power)
            & ((2 * change - power) ** 2 > floor * power)
        )
        if not moved.any():
            continue
        delta = data[4 + j] - data[1 + j]
        energy = _windows(delta[None, :] ** 2, width)[0]
        moved &= change**2 > 0.93**2 * energy * power
        if np.any(moved & exclusive):
            return True
        if not moved.any():
            continue
        # 原来就有串音时，接收轨变强也可能只是修复了它自己。只在两人合计
        # 的改变量扣除第四人后几乎为零时，才能用这次此消彼长否决新方案。
        net = data[1 + i] - data[4 + i] - delta
        overlap = extra[1 + i] - extra[4 + i] + extra[1 + j] - extra[4 + j]
        other = _windows(net[None, :] ** 2, width)[0]
        other -= np.maximum(overlap, 0) ** 2 * inverse
        if np.any(moved & (other < 0.13**2 * power)):
            return True
    return False


def _needed(
    data: np.ndarray,
    i: int,
    width: int,
    peak: float,
    transfer_floor: float,
    *,
    syllable: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    """计算欠幅窗。未抵消的原声与混音完全反向时，无法核实其归属。"""
    source = data[1 + i]
    projection = _windows(data * source, width)
    energy = projection[1 + i]
    rivals = [j for j in range(3) if j != i]
    previous = projection[1:4][rivals]
    # 只有另外两条旧轨能证明原估计相消。混音与原轨投影接近零时，
    # 仍须保护未被抵消的原声，不能让一丝同向底噪替整句背书。
    cancelled = -np.minimum(previous, 0).sum(0)
    floor = 1e-4 * peak
    exposed = (energy > floor) & (cancelled < 0.5 * energy)
    if np.any(exposed & (projection[0] <= 0)) or _moved(
        data, i, rivals, width, transfer_floor, projection
    ):
        return None
    heard = np.clip(projection[0], 0, energy)
    active = exposed | ((energy > floor) & (heard > floor))
    np.maximum(heard, energy - cancelled, out=heard, where=exposed)
    credit = projection[4:8].copy()
    if len(data) > 8:
        # 交给原先其他说话人的成分，还须被双路复核的主声部确认。
        for j in rivals:
            credit[j] = np.minimum(credit[j], projection[8 + j])
    np.maximum(credit, 0, out=credit)
    retained = credit[i] + credit[3]
    # 对明显有声或原归属几乎消失的窗，要求原有声源至少保住半幅。
    # 允许原轨间的串音，但不能把两位不同说话人的证据相加当作同一人。
    missing = retained < 0.13 * heard
    # 同一对手前后都持有的同向成分，先替他保留半幅，才可用于佐证。
    shared = np.minimum(previous, credit[rivals])
    spare = np.maximum((shared - 0.5 * previous).max(0), 0.0)
    strong = missing | (energy > 0.01 * peak)

    def disputed(supported: np.ndarray) -> np.ndarray:
        shortfall = heard - 2 * supported
        audible = strong | (shortfall**2 > floor * energy)
        return exposed & audible & (shortfall > 0)

    # 同时满足原先的总量约束和单人约束，不能由两个不够的残片凑成。
    separate = np.maximum(retained, 2 * spare)
    lost = active & (credit.sum(0) < 0.5 * heard)
    at_risk = disputed(np.minimum(retained + spare, separate))
    if not syllable:
        # 单个 10 ms 瞬态可能是旧轨间串音。若连续两个完整窗都无同人证据，
        # 即使 80 ms 平均后恢复也不能放过。
        reassigned = at_risk & ~lost
        if len(reassigned) > width and np.any(
            _windows(reassigned[None, :], width + 1) == width + 1
        ):
            return None
        other = np.where(missing, shared, previous)
        at_risk = disputed(retained + np.maximum(other.max(0), 0))

    return lost | at_risk, heard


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
        for seconds in (0.01, 0.08):
            width = round(rate * seconds)
            peak = _windows(data[1 + i : 2 + i] ** 2, width).max()
            # 旧轨还含第四人；否决移轨时取本人前后较低的全频峰窗作基准，
            # 避免强势的第四人抬高对弱词的保护下限。
            own_peak = _windows(data[4 + i : 5 + i] ** 2, width).max()
            transfer_floor = 1e-4 * min(peak, own_peak)
            for band in (data, low, high):
                check = _needed(
                    band, i, width, peak, transfer_floor, syllable=seconds == 0.08
                )
                if check is None:
                    return None
                lost, heard = check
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
