"""检查拥挤的残差在移除某位声称的参与者后是否变成单声源喵。

如果移除一人后剩余部分被 diarizer 判成单声源，说明本来挤在一起的其实是多个独立声源。
"""

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from .activity_identity import holds_identity
from .context import _DecomposerContext
from .types import _SpeechCandidate


def observed_overlaps(engine: _DecomposerContext, x: np.ndarray) -> bool:
    """确认原混音在两个时间偏移下都能被 diarizer 观察到双人同时活动喵。

    至少要累计 0.5 s 的双人重叠，否则不值得走后续的多子集拆分。
    """
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    # 用 0 和 0.8 s 两个偏移各读一次，避免某个偏移恰好撞上 diarizer 的边界效应。
    for offset in (0, round(0.8 * engine.sample_rate)):
        rows = diarizer.local_activity([normalize_level(x)], offset)
        if rows is None:
            return False
        labels, _, hop = rows
        if (labels[0].sum(-1) >= 2).sum() * hop < 0.5:
            return False
    return True


def activity_support(
    engine: _DecomposerContext, x: np.ndarray, tracks: list[_SpeechCandidate]
) -> bool:
    """用 diarizer 交叉验证这组轨确实各自是独立声源喵。

    构造原混音、各单轨、各轨补回残差、两两相加补回残差等多种片段，
    检查单轨是否被判成多声源、两两组合是否真能同时检回两个人。
    """
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    z = np.stack([c.audio for c in tracks])
    n = len(z)
    rate = engine.sample_rate
    # rem 是这些轨没解释掉的部分，补回去才能还原「只剩这些人」的真实混音。
    rem = x - z.sum(0)
    pairs = list(combinations(range(n), 2))
    clips = [
        normalize_level(a)
        for a in (x, *z, *(a + rem for a in z), *(z[i] + z[j] + rem for i, j in pairs))
    ]
    for offset in (0, round(0.8 * rate)):
        rows = diarizer.local_activity(clips, offset)
        if rows is None:
            return False
        labels, centers, hop = rows
        active = labels.sum(-1)
        singles = active[1 : 1 + n]
        complements = active[1 + n : 1 + 2 * n]
        # 每帧中心附近 ±1/40 s（步进 4 采样）取窗，判断该轨在该帧是否真的有声音。
        pos = np.clip(
            centers[:, None] + np.arange(-rate // 40, rate // 40, 4), 0, len(x) - 1
        )
        power = np.mean(z[:, pos] ** 2, axis=-1)
        aud = power > 0.01 * power.max(1, keepdims=True)
        # 分段编号遇到静音会跳号，所以这里只查「声称是孤立信号」里是否出现同时双声源；
        # 连续性由后续用两半真实音频做的检查独立负责。
        if np.any(((singles >= 2) & aud).sum(1) * hop > 0.10) or np.any(
            ((complements >= 2) & aud).sum(1) * hop > 0.10
        ):
            return False
        for k, (i, j) in enumerate(pairs):
            both = (
                aud[i]
                & aud[j]
                & (singles[i] == 1)
                & (singles[j] == 1)
                & (complements[i] == 1)
                & (complements[j] == 1)
            )
            # 两人必须在原混音和「去掉其它人之后的真实残差」里都能被同时检出；
            # 只留下其中一人时，同一时刻的那次观测也必须随之消失。
            on = both & (active[0] >= 2) & (active[1 + 2 * n + k] >= 2)
            if on.sum() * hop < 0.45 or on.sum() < 0.45 * both.sum():
                return False
        # 身份一致性只在第一个偏移上验一次就够，第二个偏移只是补充活动证据。
        if offset == 0 and not holds_identity(
            engine, tracks, labels[1 : 1 + n], centers, hop
        ):
            return False
    return True
