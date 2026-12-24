"""让独立发现的说话人槽位跨共享窗口上下文延续下去喵。"""

from __future__ import annotations

from .sung_evidence import correlation
from .types import _SpeechCandidate


def match_overlap(
    previous: dict[int, _SpeechCandidate],
    current: list[_SpeechCandidate],
    offset: int,
    threshold: float,
) -> dict[int, _SpeechCandidate] | None:
    """把上一窗口的槽位与当前窗口候选按重叠段对齐，产生歧义时返回 None 喵。"""
    n = min(len(next(iter(previous.values())).audio) - offset, len(current[0].audio))
    # 重叠区为空就无从比较
    if n <= 0:
        return None
    matched = {}
    unused = []
    for c in current:
        scores = []
        for k, p in previous.items():
            # 双方都有 speaker_id 但不一致，直接不能配
            if c.speaker_id and p.speaker_id != c.speaker_id:
                continue
            a, b = p.audio[offset : offset + n], c.audio[:n]
            # 两边在重叠区内的能量占比都超过 0.5%，才算「有活跃」可谈波形相关
            active = (
                min(
                    float(a @ a) / max(1e-12, float(p.audio @ p.audio)),
                    float(b @ b) / max(1e-12, float(c.audio @ c.audio)),
                )
                > 0.005
            )
            identity = float(p.embedding @ c.embedding)
            if identity < threshold:
                continue
            affinity = correlation(a, b) if active else 0.0
            # 活跃时波形相关度还得 >=0.70
            if active and affinity < 0.70:
                continue
            # 不活跃时仅靠 embedding，门槛更高；有 speaker_id 的除外
            if (
                not active
                and identity < max(0.62, threshold + 0.08)
                and not c.speaker_id
            ):
                continue
            scores.append((1 + affinity if active else identity, k))
        scores.sort(reverse=True)
        if not scores:
            unused.append(c)
            continue
        # 前两名得分差太小说明归属不明确，宁可整组放弃
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.12:
            return None
        k = scores[0][1]
        if k in matched:
            return None
        matched[k] = c
    # 只有旧槽位全部被唯一认领后才允许开新槽位；
    # 静默之后模糊回归的声音不应把说话人数量撑大
    if unused and set(matched) != set(previous):
        return None
    for j, c in enumerate(unused, max(previous) + 1):
        matched[j] = c
    return matched
