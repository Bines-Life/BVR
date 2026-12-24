"""在已验证的 vocal-bus 结果与先前隔离出的语音一致时，保留后者喵。

本喵只认高度吻合、又不和其他人撞车的旧 guide，宁可少留也不乱留～
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import combinations
from math import ceil

import numpy as np

from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .shift_consensus import disputed_tiles
from .sung_evidence import correlation
from .types import _SpeechCandidate


def retained_guides(
    old: list[_SpeechCandidate], parts: list[_SpeechCandidate], rate: int
) -> tuple[list[_SpeechCandidate], bool]:
    """尝试把旧 guide 放回它在 ``parts`` 里对应的那一条，返回新列表和是否替换过。

    要求相关性够高、唯一匹配、说话人一致、波形距离近且没有争议 tile，缺一条就跳过喵。
    """
    saved = list(parts)
    taken = set()
    for guide in old:
        # 逐个旧 guide 找最像的 part，相关性矩阵按列取 argmax
        affinity = [correlation(guide.audio, c.audio) for c in parts]
        k = int(np.argmax(affinity))
        c = parts[k]
        # 一串否决条件：已被占用、身份存疑、说话人不同，或相关性/互相关/波形差越界
        if (
            k in taken
            or guide.identity_ambiguous
            or c.speaker_id != guide.speaker_id
            or affinity[k] < 0.96
            or max(abs(a) for i, a in enumerate(affinity) if i != k) > 0.15
            or np.linalg.norm(c.audio - guide.audio) > 0.24 * np.linalg.norm(c.audio)
            or np.any(disputed_tiles(guide.audio[None, :], c.audio[None, :], rate))
        ):
            continue
        # 用 guide 本体替换 part，并记上保留来源，方便后面追溯冲突
        saved[k] = replace(
            guide,
            origins=tuple(
                dict.fromkeys((*guide.origins, *c.origins, "retained_consensus_guide"))
            ),
        )
        taken.add(k)
    return saved, bool(taken)


def verify_retained(
    engine: _DecomposerContext,
    mix: np.ndarray,
    dry: np.ndarray,
    parts: list[_SpeechCandidate],
) -> bool:
    """分段检查混音与伴奏在场时，参与活动性验证的 source 数量是否始终合格。

    任何一窗出现超过 3 个活跃 source，或 ``confirms_activity`` 不通过，就直接判否喵。
    """
    # 实际写出去的就是这个混合结果，所以要带 bed 和不带 bed 都验一遍，
    # 不能只信推导它的那份 proposal。
    rate = engine.sample_rate
    # 每窗最长 8 秒，窗之间大约隔 6 秒滑动取样，兼顾速度和覆盖
    width = min(len(mix), 8 * rate)
    for lo in np.linspace(
        0, len(mix) - width, 1 + ceil((len(mix) - width) / (6 * rate))
    ).astype(int):
        sl = slice(lo, lo + width)
        local = [replace(c, audio=c.audio[sl]) for c in parts if np.any(c.audio[sl])]
        # 本窗里活跃的 candidate 不足 2 条，无法构成多人对比，跳过
        if len(local) < 2:
            continue
        # 超过 3 条说明分离结果在这窗已经炸开，直接否决
        if len(local) > 3:
            return False
        signals = [c.audio for c in local]
        if not all(
            confirms_activity(engine, z[sl], signals, local) for z in (mix, dry)
        ):
            return False
    return True


def guide_combinations(
    old: list[_SpeechCandidate], parts: list[_SpeechCandidate], rate: int
) -> Iterator[tuple[list[_SpeechCandidate], bool]]:
    """按组合枚举可保留的旧 guide 方案，优先保留最完整的那些 track。

    子集大小从大到小、同大小按波形相关度之和从高到低排，最后再兜底产出原始 ``parts`` 喵。
    """
    saved, _ = retained_guides(old, parts, rate)
    # 只挑出被旧 guide 成功替换掉的位置，后面只在这些位置上做组合
    matched = [i for i, c in enumerate(saved) if c is not parts[i]]
    affinity = {i: correlation(saved[i].audio, parts[i].audio) for i in matched}
    # 最多只有 3 条旧 track 有资格，如果没法一起安全保留，
    # 那组原始独立分离的结果也还值得再验一次。
    for size in range(len(matched), 0, -1):
        for group in sorted(
            combinations(matched, size), key=lambda g: -sum(affinity[i] for i in g)
        ):
            yield [saved[i] if i in group else c for i, c in enumerate(parts)], True
    # 兜底：一条旧 guide 都没保留，把原样 parts 交出去让调用方自己判断
    yield parts, False
