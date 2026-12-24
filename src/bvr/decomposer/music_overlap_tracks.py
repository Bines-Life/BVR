"""在不改动其他 speaker 和 turn 的前提下，为验证过的语音 image 指定归属喵。"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .context import _DecomposerContext
from .types import _SpeechCandidate


def assign_pair(
    engine: _DecomposerContext,
    tracks: list[_SpeechCandidate],
    pair: list[_SpeechCandidate],
    anchors: dict[int, np.ndarray],
    lo: int,
    hi: int,
    offset: int,
) -> tuple[int, int] | None:
    """给这一块里的两个语音 image 找最合适的 track 下标，返回 (i, j) 或 None 喵。

    会先用最小二乘检查这块的旧音频能不能被两条新 image 解释，解释不了就返回 None；
    再对每个候选 track 打分，最后挑总分最高、且覆盖所有活跃 track 的那组排列。
    """
    rate = engine.sample_rate
    duration = hi - lo
    # 旧 clips 与这一块有交集的 track 才算活跃，数量必须在 1 到 2 之间喵。
    active = [
        i
        for i, t in enumerate(tracks)
        if any(round(e * rate) > lo and round(s * rate) < hi for s, e, _ in t.clips)
    ]
    if not 1 <= len(active) <= 2:
        return None
    signals = np.column_stack(
        [c.audio[offset : offset + duration] for c in pair]
    ).astype(np.float64)
    old = sum((tracks[i].audio[lo:hi] for i in active), start=np.zeros(duration))
    # 旧的 turn 片段可能各自都混着两个声音，所以先验证旧的总和能不能被解释，
    # 再谈用它身上的临时 speaker 标签来分配喵。
    coeff, _, rank, _ = np.linalg.lstsq(signals, old, rcond=None)
    err = old - signals @ coeff
    energy = old @ old
    # 一个轻轻的字可能会在全局拟合还不错的情况下悄悄消失。两条 guide 里都没有
    # 明显支持的部分如果占比太大，这个提案就直接否掉喵。
    missing = old[np.max(np.abs(signals), axis=1) < 0.05 * np.abs(old)]
    if (
        energy <= 1e-12
        or rank < 2
        or np.any(coeff < 0)
        or err @ err > 0.27 * energy
        or missing @ missing > 0.02 * energy
    ):
        return None
    # 可分配的 slot 数受 max_speakers 和 num_speakers 共同限制。
    limit = min(
        engine.config.max_speakers,
        engine.config.num_speakers
        if engine.config.num_speakers > 0
        else engine.config.max_speakers,
    )
    ids = list(range(min(len(tracks) + 1, limit)))
    scores = np.full((2, len(ids)), -np.inf)
    embeddings = np.stack([c.embedding for c in pair])
    match = engine._engine_config.match_threshold
    # 已注册身份的 track，同一 speaker_id 只允许落在同一个下标上。
    registered = {t.speaker_id: i for i, t in enumerate(tracks) if t.speaker_id}
    for i in ids:
        # i 超出现有 track 数表示要新建一条 track：只有对方没有已知 speaker_id 才行。
        if i >= len(tracks):
            for j, c in enumerate(pair):
                if c.speaker_id not in registered:
                    scores[j, i] = 0.0
            continue
        t = tracks[i]
        # 这个 track 在块外还有残留 clip，或者之前写过 anchor，就按 embedding 身份打分。
        retained = any(
            round(s * rate) < lo or round(e * rate) > hi for s, e, _ in t.clips
        )
        if retained or i in anchors:
            anchor = anchors.get(i, t.embedding)
            if anchor.size != embeddings.shape[1]:
                continue
            sim = embeddings @ anchor
            for j in range(2):
                # 不仅要过 match 阈值，还要比对另一个人的相似度高出 consistency margin。
                if (
                    sim[j] >= match
                    and sim[j] - sim[1 - j]
                    >= engine.config.extraction_consistency_margin
                ):
                    scores[j, i] = 2 + sim[j]
        else:
            # 整条 track 都落在块内时，比波形相关度更直接，得分起点 1。
            waveform = t.audio[lo:hi]
            denom = np.linalg.norm(waveform) * np.linalg.norm(signals, axis=0)
            scores[:, i] = 1 + np.clip(
                waveform @ signals / np.maximum(denom, 1e-12), 0.0, 1.0
            )
        # 身份冲突直接判负无穷：track 和 candidate 已知是不同 speaker，
        # 或者 candidate 的已知 speaker 属于别的下标，都不许配在一起喵。
        for j, c in enumerate(pair):
            if t.speaker_id and t.speaker_id != c.speaker_id:
                scores[j, i] = -np.inf
            if c.speaker_id and registered.get(c.speaker_id, i) != i:
                scores[j, i] = -np.inf
    # 枚举两个不同 slot 的排列，要求所有活跃 track 都被覆盖到，取总分最高的喵。
    options = [
        (scores[0, i] + scores[1, j], i, j)
        for i, j in permutations(ids, 2)
        if all(k in (i, j) for k in active)
    ]
    if not options:
        return None
    score, i, j = max(options, key=lambda item: item[0])
    return (i, j) if np.isfinite(score) else None


def spliced_clips(
    old: tuple[tuple[float, float, float], ...],
    new: tuple[tuple[float, float, float], ...],
    lo: float,
    hi: float,
    begin: float,
    left_fade: float,
    right_fade: float,
) -> tuple[tuple[float, float, float], ...]:
    """拼出新的 clip 列表：保留旧 clip 在块外的部分，再并入新 clips 喵。

    lo..hi 是替换区间，begin 是 new 相对整段音频的时间偏移；边界各让出
    left_fade、right_fade 秒当作过渡，重叠或相邻的 clip 会合并并取较大的置信度。
    """
    spans = []
    for s, e, p in old:
        # 旧 clip 在替换区间左边的部分保留到 lo + left_fade，给淡入留一段交叠喵。
        if s < lo + left_fade:
            spans.append((s, min(e, lo + left_fade), p))
        # 伸出 hi - right_fade 右边的旧尾巴同理保留，中间的交给新 clips。
        if e > hi - right_fade:
            spans.append((max(s, hi - right_fade), e, p))
    # 新 clips 的时间是相对块起点的，加上 begin 挪回全局时间轴。
    spans.extend((max(lo, begin + s), min(hi, begin + e), p) for s, e, p in new)
    result: list[tuple[float, float, float]] = []
    for s, e, p in sorted(spans):
        # 零长或负长的片段直接丢掉。
        if e <= s:
            continue
        # 和上一个片段重叠或首尾相接就合并，置信度取两者较大值。
        if result and s <= result[-1][1]:
            a, b, q = result[-1]
            result[-1] = (a, max(b, e), max(q, p))
        else:
            result.append((s, e, p))
    return tuple(result)
