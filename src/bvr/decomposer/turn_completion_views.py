"""找出同时跟踪两个已知片段的分离器都支持的背景波形喵。

在两种上下文长度下各看一遍，只有两路估计都同意的残差片段才算可信。
"""

import numpy as np

from .soundtrack_faint import _matched_lane, _shared_residual
from .sung_evidence import correlation, scores


def local_views(engine, mix, background, track, anchors, a, b):
    """在 `[a, b]` 附近以 1.0 与 0.75 两种上下文倍率构造局部视图喵。

    每个视图包含窗口范围、两路分离器对齐后的轨道，以及它们共享的残差；
    只要有一路分离结果被判成非纯语音（或不是语音），就返回空列表放弃。
    """
    r = engine.sample_rate
    views = []
    for context in (1.0, 0.75):
        # 上下文按片段长度 `b - a` 的倍数向两侧扩展，再夹到音频范围内。
        pad = (b - a) * context
        lo = max(0, round((a - pad) * r))
        hi = min(len(mix), round((b + pad) * r))
        block, old = mix[lo:hi], track.audio[lo:hi]
        # anchors 的时间区间转成相对当前窗口的切片，供 `_matched_lane` 对齐用。
        refs = [slice(round(s * r) - lo, round(h * r) - lo) for s, h in anchors]
        region = slice(round(a * r) - lo, round(b * r) - lo)
        lanes = []
        for model in (engine._pair_separator, engine._wideband):
            lane = _matched_lane(model.separate(block), old, refs)
            if lane is None:
                return []
            p = scores(engine, lane[region])
            # 目标区域必须是纯语音：speech <= 0.80、singing < 0.25、music < 0.45 都不达标。
            if p["speech"] <= 0.80 or p["singing"] >= 0.25 or p["music"] >= 0.45:
                return []
            lanes.append(lane)
        part = _shared_residual(*lanes, old, background[lo:hi])
        views.append((lo, hi, lanes, part))
    return views


def agreed_part(views, lo, hi, background):
    """比较各视图在 `[lo, hi]` 上的残差估计，挑出彼此一致的那一段返回喵。

    两路分离器相关 < 0.67、视图间残差相关 < 0.87、能量不足或与背景不像，
    任意一条不满足都返回 `None`。
    """
    estimates = []
    for start, _, (pair, triple), residual in views:
        sl = slice(lo - start, hi - start)
        # 同一视图内，两人模型与三人模型的残差必须足够一致。
        if correlation(pair[sl], triple[sl]) < 0.67:
            return None
        estimates.append(residual[sl])
    # 不同上下文的残差要彼此一致，且能量至少是背景的 12%。
    if correlation(*estimates) < 0.87 or min(
        np.linalg.norm(z) for z in estimates
    ) < 0.12 * np.linalg.norm(background):
        return None
    # 残差还得真的和背景波形有可观的相关（> 0.23），不然只是噪声。
    if min(correlation(z, background) for z in estimates) < 0.23:
        return None
    return estimates[0]
