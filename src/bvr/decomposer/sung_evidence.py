"""判断一条孤立声源上是不是真的在唱，而不是语音下面垫了音乐喵。

只看语义模型的 singing 概率还不够，还要看时间上是否自洽。
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .._audio_clock import finite_real
from .._soundscape_taxonomy import family_scores
from ..audio import normalize_level
from .context import _DecomposerContext


def scores(
    engine: _DecomposerContext, x: np.ndarray, *, strict: bool = False
) -> dict[str, float]:
    """先归一化电平，再返回语义模型给出的各家族概率字典喵。"""
    assert engine._semantic is not None
    labels = engine._semantic.probabilities(normalize_level(x), engine.sample_rate)
    if strict and (
        not isinstance(labels, dict)
        or not labels
        or any(
            not isinstance(label, str)
            or not label.strip()
            or not 0 <= finite_real(value, "tag probability") <= 1
            for label, value in labels.items()
        )
    ):
        # 不能让 NaN 在按类别取最大值时悄悄消失。
        raise ValueError("无有效的语义分类证据")
    return family_scores(labels)


def sung_confidence(engine: _DecomposerContext, x: np.ndarray) -> float:
    """要求整段和多个互不相交的子片段都明确是唱歌，返回 singing 概率（否则 0.0）喵。"""
    rate = engine.sample_rate
    # 短于 1.8 s 或几乎是静音的片段，不配下「在唱」的结论。
    if len(x) < 1.8 * rate or np.linalg.norm(x) < 1e-7:
        return 0.0
    whole = scores(engine, x)
    # 整体 singing 至少 0.36，而且要比 speech 高出 0.10，才算明确的唱。
    if whole["singing"] < max(0.36, whole["speech"] + 0.10):
        return 0.0
    support = 0
    # 切成约 1.6 s 的小段，至少两段独立支持才算数。
    for part in np.array_split(x, max(2, round(len(x) / (1.6 * rate)))):
        # 能量不到全长均值 1.5% 的静音子段直接跳过。
        if np.mean(part * part) < 0.015 * np.mean(x * x):
            continue
        s = scores(engine, part)
        # 有一段明显是纯语音（speech > 0.75 且 singing < 0.20），整段就一票否决。
        if s["speech"] > 0.75 and s["singing"] < 0.20:
            return 0.0
        if s["singing"] >= 0.20 and s["singing"] >= s["speech"] + 0.04:
            support += 1
    return whole["singing"] if support >= 2 else 0.0


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """求两段波形的余弦相似度，能量为零时返回 0 而不是炸掉喵。"""
    return float((a @ b) / max(1e-12, float(np.linalg.norm(a) * np.linalg.norm(b))))


def consistent_role(
    engine: _DecomposerContext,
    x: np.ndarray,
    role: Literal["speech", "music"],
    *,
    strict: bool = False,
) -> bool:
    """检查这条声像在整段节目里的各个时间片是否始终扮演同一角色喵。

    `role` 为 `"speech"` 时要求每片都像纯说话；为 `"music"` 时要求少说话、多音乐。
    有任意一段不符合就返回 `False`，没有任何有效片段也返回 `False`。
    """
    # 互不相交的时间片必须对整段节目里的这些空间声像给出同样的结论；
    # 真说话人旁边的背景音乐，不能被当成一条「歌曲总线」。
    rate = engine.sample_rate
    active = False
    # 低于全长平均能量 1.5% 的片段当作静音，不参与判定。
    floor = 0.015 * float(np.mean(x * x))
    for chunk in np.array_split(x, max(2, round(len(x) / (2.5 * rate)))):
        if not len(chunk) or np.mean(chunk * chunk) <= max(1e-14, floor):
            continue
        s = scores(engine, chunk, strict=strict)
        if role == "speech":
            if s["speech"] < 0.68 or max(s["music"], s["singing"]) > s["speech"] - 0.18:
                return False
        elif s["speech"] > 0.28 or s["music"] < 0.38:
            return False
        active = True
    return active
