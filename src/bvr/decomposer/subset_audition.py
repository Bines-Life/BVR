"""在互不相交的片段上逐个跟踪每一对说话人，包括解码器意见不一致的区间喵。

只有多组模型、双向交叉验证都覆盖到每一小段，这个配对才被采信。
"""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from ..separation import SepFormerSeparator
from ..separation.wideband import WidebandSeparator
from .recursive_four import _narrow, affinity


def _tiles(target: np.ndarray, heard: np.ndarray, rate: int) -> np.ndarray:
    """按短窗比较目标波形与听到的波形是否一致，返回每窗是否通过的布尔矩阵喵。

    窗口宽度约 0.22 s、相邻重叠一半；几乎无声的窗口直接算通过，不苛责。
    """
    # 固定长度、互相重叠、且贴着边界对齐的观测窗：最后一个 hop 之后 10 ms 的尾音，
    # 不该拿去和整段被 pad 过的音节比较。
    n = target.shape[1]
    width = min(n, round(0.22 * rate))
    starts = list(range(0, n - width + 1, max(1, width // 2)))
    if starts[-1] != n - width:
        starts.append(n - width)

    def chunks(signal):
        """按预定的起点把信号切成重叠的等宽窗口，堆到 axis=1 上喵。"""
        return np.stack([signal[:, i : i + width] for i in starts], axis=1)

    a, b = chunks(target), chunks(heard)
    ea = (a * a).sum(-1)
    eb = (b * b).sum(-1)
    power = np.maximum(ea, eb)
    # 功率不到该路峰值 2.5% 的窗口视为静音，不参与一致性判断。
    active = power > 0.025 * power.max(1, keepdims=True)
    # 活跃窗口要求相关 > 0.65，且两路能量之比落在 0.14～约 7 倍以内。
    return ~active | (
        ((a * b).sum(-1) > 0.65 * np.sqrt(ea * eb))
        & (np.minimum(ea, eb) > 0.14 * power)
    )


def _assignment(
    target: np.ndarray, raw: np.ndarray, cue: slice
) -> tuple[np.ndarray, np.ndarray]:
    """在 `cue` 区间用匈牙利算法求目标与解码输出的最佳一一匹配，返回排序后的行和对应矩阵喵。"""
    corr = affinity(target[:, cue], raw[:, cue])
    _, order = linear_sum_assignment(-corr)
    return raw[order], corr[:, order]


def _reliable(matrix: np.ndarray) -> np.ndarray:
    """筛出真正靠得住的配对：对角相关 > 0.88，且与其它列相关差都 < 0.27 喵。"""
    diagonal = np.diag(matrix)
    return (diagonal > 0.88) & (np.max(abs(matrix - np.diag(diagonal)), axis=1) < 0.27)


def corroborated_pairs(
    x: np.ndarray,
    y: np.ndarray,
    pair: WidebandSeparator,
    wide: WidebandSeparator,
    narrow: SepFormerSeparator,
    rate: int,
) -> bool:
    """验证这些目标音轨两两配对在多个模型、两个方向上都被稳定地重构出来喵。

    条件太苛刻？但你想想，少验证一项后面就可能把两个人拼成一条轨。
    """
    # 每一对都必须在挑战里同时出现：如果只拿交换后的一对去做差，
    # 可能会把错误的配对藏起来。残差始终从原始输入构造，绝不用目标相加代替。
    n = len(y)
    cut = len(x) // 2
    all_pairs = list(combinations(range(n), 2))
    covered: dict[tuple[int, int, int], np.ndarray] = {}
    models: dict[tuple[int, int, int], set[str]] = {}
    # 5 阶 3300 Hz 低通，给窄带模型与宽带模型对齐同一个频段。
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(a):
        """对信号做零相位低通，并保持 float32 省内存喵。"""
        return sosfiltfilt(sos, a).astype("float32")

    for name, size, decode in [
        ("duet", 2, pair.separate),
        ("wide", 3, wide.separate),
        ("narrow", 3, lambda a: _narrow(narrow, a)),
    ]:
        for group in combinations(range(n), size):
            ids = list(group)
            outside = [k for k in range(n) if k not in group]
            # 先把不在这一组里的轨减掉，再让模型只针对剩下的几人解码。
            raw = decode(x - y[outside].sum(0))
            target = y[ids]
            if raw is None or raw.shape != target.shape or not np.isfinite(raw).all():
                return False
            if name == "narrow":
                raw = low(raw)
                target = low(target)
            # 两个方向各做一次：前半段定匹配、后半段验证，再反过来做一遍。
            for direction, (cue, test) in enumerate(
                [
                    (slice(None, cut), slice(cut, None)),
                    (slice(cut, None), slice(None, cut)),
                ]
            ):
                heard, mat = _assignment(target, raw, cue)
                ref = target[:, test]
                observed = heard[:, test]
                stable = _reliable(mat) & _reliable(affinity(ref, observed))
                agreement = _tiles(ref, observed, rate)
                for i, j in combinations(range(size), 2):
                    if not (stable[i] and stable[j]):
                        continue
                    key = (ids[i], ids[j], direction)
                    models.setdefault(key, set()).add(name)
                    # 只有通过全局分配的估计才有资格为某个小窗作证；
                    # 同时另一个人真实的波形也必须在场，缺一个都不算。
                    ok = agreement[i] & agreement[j]
                    covered[key] = covered.get(key, np.zeros_like(ok)) | ok
    # 每一对、每个方向都要至少两种模型作证，而且所有小窗都被通过记录覆盖到。
    return all(
        len(models.get((i, j, d), ())) >= 2 and covered[i, j, d].all()
        for i, j in all_pairs
        for d in (0, 1)
    )
