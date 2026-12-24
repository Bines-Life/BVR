"""针对每个说话人，在短候选事件的前后取提示来做交叉质询喵。"""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .sung_evidence import correlation
from .types import _SpeechCandidate

# 事件三元组：来源序号、起始采样点、结束采样点。
Event = tuple[int, int, int]


def _event_response(sources, probe, event, speaker, scores) -> bool:
    """检查某个 probe 能否支撑该事件归属给 speaker，返回是否通过喵。"""
    owner, lo, hi = event
    local = sources[:, lo:hi]
    size = np.linalg.norm(local, axis=1)
    # 归属者本身在该区间没有能量，事件根本无从谈起。
    if size[owner] <= 1e-6:
        return False
    # 每个可听声源估一个增益。静音的竞争者仍算负向提示，
    # 但不放进回归矩阵，免得出现病态列。
    active = np.flatnonzero(size >= 0.08 * size[owner])
    design = local[active].T
    # 归一化后的设计矩阵条件数超过 10 就认输，结果不可信。
    if np.linalg.cond(design / size[active]) > 10:
        return False
    i = int(np.flatnonzero(active == owner)[0])
    y = probe[lo:hi]
    gain = float(np.linalg.lstsq(design, y, rcond=None)[0][i])
    if speaker != owner:
        # 被静音的 probe 证明不了选择性，所以它必须自己更偏向保留的那组声音，
        # 而不是事件提议的归属者。
        return (
            scores[speaker] >= 0.50
            and scores[speaker] - scores[owner] >= 0.15
            and abs(gain) <= 0.35
        )
    # 归属者自己：相关 >= 0.78、领先所有对手至少 0.20、增益在 [0.55, 1.6]，
    # 且 probe 与原始声源的相关 >= 0.85。
    return (
        scores[owner] >= 0.78
        and scores[owner] - max(s for j, s in enumerate(scores) if j != owner) >= 0.20
        and 0.55 <= gain <= 1.6
        and correlation(y, local[owner]) >= 0.85
    )


def supported_events(
    engine: _DecomposerContext,
    mix: np.ndarray,
    sources: np.ndarray,
    parts: list[_SpeechCandidate],
    events: list[Event],
) -> list[Event]:
    """用每个候选的两段交替提示去质询所有事件，返回仍然站得住的事件列表喵。"""
    rate = engine.sample_rate
    extractor = engine._extractor
    if not events or extractor is None or not engine.config.enable_target_extraction:
        return []
    # 所有事件共享同一份响应。所有被提名的时间（含两侧保护带）都不能进提示，
    # 否则事件等于自己给自己作证，哼，想得美。
    eligible = np.ones(len(mix), dtype=bool)
    # 两侧各留 0.25 秒保护带，覆盖 event 边界溢出。
    margin = round(0.25 * rate)
    for _, lo, hi in events:
        eligible[max(0, lo - margin) : hi + margin] = False
    padded = np.pad(mix, (0, max(0, 4 * rate - len(mix))))
    passing = events.copy()
    for j, c in enumerate(parts):
        inside = np.zeros(len(mix), dtype=bool)
        for a, b, _ in c.clips:
            inside[max(0, round(a * rate)) : round(b * rate)] = True
        pos = np.flatnonzero(eligible & inside)
        # 可用于建提示的样本不足 1.2 秒，就没法做交叉验证。
        if len(pos) < 1.2 * rate:
            return []
        first, second = np.array_split(pos, 2)
        # 把候选切成前后两半，轮流当提示和测试集，防止自己背答案。
        for enroll, test in ((first, second), (second, first)):
            unit = np.pad(c.audio[enroll], (0, round(0.09 * rate)))
            # 拼到至少 3.2 秒，太短的提示提不出稳定声纹。
            cue = np.tile(unit, int(np.ceil(3.2 * rate / len(unit))))
            probe = extractor.extract(padded, reference=normalize_level(cue))[
                : len(mix)
            ]
            if len(probe) != len(mix) or not np.isfinite(probe).all():
                return []
            scores = [correlation(probe[test], z[test]) for z in sources]
            passing = [
                ev for ev in passing if _event_response(sources, probe, ev, j, scores)
            ]
            if not passing:
                return []
    return passing
