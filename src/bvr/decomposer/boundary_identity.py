"""判断一小段波形到底属于两位已知竞争声音中的哪一位喵。"""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .sung_evidence import correlation


def _flanks(source, width, middle, offset):
    """从 `source` 的 `offset` 处循环截取「左翼 + 中间 + 右翼」结构，并把中间挖空喵。"""
    length = 2 * width + middle
    # 循环取余，起点超出长度时回绕；np.resize 不够长会自动重复填充
    pos = round(offset * len(source)) % len(source)
    result = np.resize(normalize_level(source), pos + length)[pos:]
    result[width : width + middle] = 0
    # 中间空洞两侧各加约 16ms 的线性淡入淡出，避免硬切造成瞬态
    fade = max(1, round(0.016 * width))
    result[width - fade : width] *= np.linspace(1, 0, fade)
    result[-width : -width + fade] *= np.linspace(0, 1, fade)
    return result


def _vote(model, source, refs, width, target):
    """让分离器判断中间目标段归哪一路，返回两路各自与目标的投影系数；不明确则返回 None 喵。"""
    outputs = model.separate(source)
    if outputs is None:
        return None
    # 两翼上都要同时跟踪两个标签；输出通道顺序每次运行都可能不同
    ranks = np.array(
        [
            [
                [correlation(z[k], q[k]) for q in refs]
                for k in (slice(0, width), slice(-width, None))
            ]
            for z in outputs
        ]
    )
    ids = ranks.mean(axis=1).argmax(axis=0)
    # 两翼必须指向不同通道，且相关度 >=0.54、两标签差距 >=0.15 才算数
    if ids[0] == ids[1] or any(
        ranks[i, :, k].min() < 0.54
        or (ranks[i, :, k] - ranks[i, :, 1 - k]).min() < 0.15
        for k, i in enumerate(ids)
    ):
        return None
    power = max(1.0e-10, float(target @ target))
    return [float(outputs[i][width:-width] @ target) / power for i in ids]


def matches_boundary(engine, query, owner, rival):
    """两个分离器都必须稳住两翼、且不把任何一侧的线索混进 query，返回布尔值喵。"""
    rate = engine.sample_rate
    # 需要成对分离器和 wideband 分离器都在，长度也要落在合理区间
    if (
        engine._pair_separator is None
        or engine._wideband is None
        or min(len(owner), len(rival)) < 0.75 * rate
        or not 0.12 * rate <= len(query) <= 0.85 * rate
        or np.linalg.norm(query) < 1.0e-6
    ):
        return False
    width = round(0.78 * rate)
    third = []
    for i in range(2):
        # 两轮分别换不同的偏移和音量比例，避免结果只对某一种增益巧合成立
        a = _flanks(owner, width, len(query), 0.17 + 0.23 * i)
        b = _flanks(rival, width, len(query), 0.48 + 0.23 * i) * (
            0.85 if i == 0 else 1.21
        )
        target = normalize_level(query) * (0.90 if i == 0 else 1.05)
        signal = a + b
        signal[width:-width] = target
        vote = _vote(engine._pair_separator, signal, (a, b), width, target)
        # 成对分离器应把目标明确判给 owner（>=0.80）而非 rival（<=0.20）
        if vote is None or vote[0] < 0.80 or vote[1] > 0.20:
            return False
        # 留第三路输出给中间可能出现的陌生声音
        vote = _vote(engine._wideband, signal, (a, b), width, target)
        if vote is None or vote[1] > 0.20 or vote[0] < 0.30:
            return False
        third.append(vote[0])
    return max(third) >= 0.75
