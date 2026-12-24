"""在已识别的说话人上同时使用全频带与窄带两套独立估计喵。

宽带、窄带各自跟踪一遍，再按权重合成，最后对同时发声处做交叉校验。
"""

from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from .recursive_four import _narrow, affinity
from .turn_observation import follow_cues, solo_masks


def turn_images(engine, x, support):
    """依据支持度矩阵 `support` 生成对齐后的各说话人波形矩阵，失败返回 `None` 喵。

    先用宽带/两人模型，再用窄带模型，各按独白锚点对齐一次；重叠处要求两套估计一致。
    """
    rate = engine.sample_rate
    # 三个人就用三分模型，两个人用两人模型。
    wide = engine._wideband if len(support) == 3 else engine._pair_separator
    raw = wide.separate(x)
    if raw is None:
        return None
    anchors = solo_masks(support)
    a = follow_cues(x, raw, anchors, rate)
    if a is None:
        return None
    raw = _narrow(engine._blind_separator, x)
    if raw is None:
        return None
    b = follow_cues(x, raw, anchors, rate)
    if b is None:
        return None
    # 两套估计都做同一个 3300 Hz 低通，方便逐点比较。
    sos = butter(5, 3300, fs=rate, output="sos")
    al, bl = sosfiltfilt(sos, np.stack((a, b))).astype("float32")
    # 要查的是同时说话的那部分本身。只在独白段上吻合得好，
    # 完全可能只是把原混音切成了三份而已。
    overlap = (support > 0.5).sum(0) >= 2
    for i in range(len(support)):
        use = overlap & (support[i] > 0.5)
        mat = affinity(al[i : i + 1, use], bl[:, use])[0]
        # 自己对自己要 >= 0.76，且比对最近对手领先至少 0.28。
        if mat[i] < 0.76 or mat[i] - max(abs(np.delete(mat, i))) < 0.28:
            return None
    # 最终波形 = 宽带估计 + 0.45 *（窄带低频修正量）。
    y = a + 0.45 * (bl - al)
    # 把分配活动之外的弱泄漏抹掉；但某个强音节即使局部切分漏了起止也要保留。
    width = 2 * round(rate * 0.02) + 1
    observed = uniform_filter1d((support > 0).astype("float32"), width, axis=1)
    power = uniform_filter1d(y * y, width // 2 + 1, axis=1).clip(0)
    mixture_power = uniform_filter1d(x * x, width // 2 + 1).clip(0)
    strong = (power > 0.025 * mixture_power) & (
        power > 0.001 * power.max(axis=1, keepdims=True)
    )
    y *= np.maximum(observed, uniform_filter1d(strong.astype("float32"), width, axis=1))
    # 远处说话人的音节可能漏进一个完全没开口的人那里。
    # 只在每个已观测轮次的两侧保留一圈缓冲，缓冲之外才切掉；
    # 被误丢的短语后面会在局部重建或覆盖检查里暴露出来。
    collar = 2 * round(0.32 * rate) + 1
    nearby = maximum_filter1d((support > 0).astype("float32"), collar, axis=1)
    y *= uniform_filter1d(nearby, width // 2 + 1, axis=1)
    return y


def locally_swapped(
    target: np.ndarray, heard: np.ndarray, overlap: np.ndarray, rate: int
) -> bool:
    """整轨匹配得很好，也可能藏着两个明显被互换的音节，这里专门抓这种局部互换喵。"""
    # 以 0.24 s 为窗、半窗步进滑动，逐窗检查交叉相关是否反超自身相关。
    width = round(0.24 * rate)
    last = len(overlap) - width
    if last < 0:
        return False
    starts = list(range(0, last + 1, width // 2))
    if starts[-1] != last:
        starts.append(last)
    for lo in starts:
        sl = slice(lo, lo + width)
        both = overlap[sl]
        if both.sum() < width // 2:
            continue
        a, b = target[:, sl][:, both], heard[:, sl][:, both]
        power = (a * a).sum(1)
        if min(power) <= max(1e-9, 0.025 * max(power)):
            continue
        corr = affinity(a, b)
        cross = corr[[0, 1], [1, 0]]
        # 交叉相关两格都 > 0.75，且都比对角相关高出 0.20 以上，就是换了位。
        if (cross > 0.75).all() and (cross - np.diag(corr) > 0.20).all():
            return True
    return False


def check_pairs(engine, x, y, support):
    """对 `y` 里的每一对做两人模型复核，全部通过返回 `True` 喵。

    复核包括整轨相关、在 `support` 重叠区间的相关，以及局部互换检查。
    """
    rate = engine.sample_rate
    for i, j in combinations(range(len(y)), 2):
        ids = [i, j]
        outside = [k for k in range(len(y)) if k not in ids]
        # 把这一对以外的轨减掉，再让两人模型只分离这两个人。
        raw = engine._pair_separator.separate(x - y[outside].sum(0))
        if raw is None or raw.shape != (2, len(x)) or not np.isfinite(raw).all():
            return False
        target = y[ids]
        whole = affinity(target, raw)
        _, order = linear_sum_assignment(-whole)
        heard = raw[order]
        tests = [whole[:, order]]
        ov = (support[i] > 0.5) & (support[j] > 0.5)
        # 重叠不足 0.25 s 就不单独算一遍重叠区相关，只信任整轨矩阵。
        if ov.sum() >= 0.25 * rate:
            if locally_swapped(target, heard, ov, rate):
                return False
            tests.append(affinity(target[:, ov], heard[:, ov]))
        # 两个矩阵都要：自己相关 >= 0.75，且对对手领先 >= 0.27。
        for mat in tests:
            own = np.diag(mat)
            rival = abs(mat[[0, 1], [1, 0]])
            if np.min(own) < 0.75 or np.min(own - rival) < 0.27:
                return False
    return True
