"""把 diarization 错误归到同一条轨道上的反复出现的不同嗓音拆开喵。

只有当两个声纹都能独立复现时，才会真的切分现有波形。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby, pairwise

import numpy as np

from ..audio import normalize_level, rms_dbfs
from ..config import EngineConfig
from ..embedding import l2_normalize
from ..errors import BvrError
from ..speaker_clustering import cluster_speaker_embeddings
from .config import DecompositionConfig
from .types import _SpeechCandidate


@dataclass(frozen=True)
class _Excerpt:
    """一个分析小窗：属于哪条 clip、采样起止点以及它的声纹向量（轻到算不出时为 `None`）喵。"""

    clip: int  # 所属 clip 在候选 clips 里的序号
    start: int  # 起止采样点（相对候选波形）
    end: int
    vector: np.ndarray | None  # 小窗的 embedding；电平太低或出错时为 None


def _supported_centers(
    excerpts: list[_Excerpt],
    min_samples: int,
    rivals: Sequence[np.ndarray],
    match: float,
    margin: float,
) -> np.ndarray | None:
    """尝试把小窗聚成两个说话人中心，只有两边都足够被独立支持时才返回中心矩阵喵。

    每个中心都要在至少两条不同 clip 上被重复证实，且覆盖其大部分时长；否则返回 `None`。
    """
    # 只有 embed 成功、且时长不短于 min_samples 的小窗才有资格当锚点。
    anchors = [
        e for e in excerpts if e.vector is not None and e.end - e.start >= min_samples
    ]
    # 锚点少于 4 个，或全部挤在同一条 clip 上，根本没法交叉验证。
    if len(anchors) < 4 or len({e.clip for e in anchors}) < 2:
        return None
    # 长录音上给两两距离矩阵设上限；其余小窗在渲染阶段再分配到已接受的中心。
    if len(anchors) > 96:
        anchors = [anchors[i] for i in np.linspace(0, len(anchors) - 1, 96, dtype=int)]
    matrix = np.stack([e.vector for e in anchors if e.vector is not None])
    weights = np.array([e.end - e.start for e in anchors])
    result = cluster_speaker_embeddings(
        matrix, weights=weights, max_speakers=2, min_silhouette=0.25
    )
    # 没聚成恰好两个中心就说明这里其实只有一个人（或者是糊成一团）。
    if result.num_speakers != 2:
        return None
    centers = np.stack(result.centroids)
    labels = np.asarray(result.labels)
    clip_ids = np.array([e.clip for e in anchors])
    for label in (0, 1):
        own = labels == label
        confirmed = 0
        confirmed_clips = 0
        competing = np.stack([centers[1 - label], *rivals])
        for clip in np.unique(clip_ids[own]):
            # 一条长轮次里可能有大量几乎相同的小窗，所以身份必须匹配
            # 由「其它轮次」建出来的中心，不能自己证明自己。
            other = own & (clip_ids != clip)
            if not np.any(other):
                return None
            mean = np.average(matrix[other], axis=0, weights=weights[other])
            if float(np.linalg.norm(mean)) <= 1e-12:
                return None
            center = l2_normalize(mean)
            test = own & (clip_ids == clip)
            # lead 是与「另一中心 + 其它对手」里最近者的分差，要同时过 match 和 margin。
            score = matrix[test] @ center
            lead = score - np.max(matrix[test] @ competing.T, axis=1)
            support = int(weights[test][(score >= match) & (lead >= margin)].sum())
            confirmed += support
            confirmed_clips += int(support > 0)
        # 至少两条 clip 各自有支持，且被证实的时长达到该组总时长的 2/3。
        if confirmed_clips < 2 or confirmed < (2 / 3) * weights[own].sum():
            return None
    return centers


def _change_sample(
    audio: np.ndarray,
    left: _Excerpt,
    right: _Excerpt,
    direction: np.ndarray,
    embed: Callable[[np.ndarray], np.ndarray | None],
    rate: int,
) -> int:
    """在两个已识别声纹之间确定切换点的采样位置喵。

    先在中间区域粗搜 9 个候选点，再在最佳点附近找一处最安静的波形过零点以免咔哒。
    """
    edge = right.start
    lo, hi = (left.start + edge) // 2, (edge + right.end) // 2
    context = round(0.75 * rate)
    best, boundary = -np.inf, edge
    for cut in np.linspace(lo, hi, 9, dtype=int):
        before = embed(audio[max(left.start, cut - context) : cut])
        after = embed(audio[cut : min(right.end, cut + context)])
        if before is not None and after is not None:
            score = float((before - after) @ direction)
            if score > best:
                best, boundary = score, int(cut)
    # 在切换点附近切在安静的波形过零点，免得两条 stem 上都留下咔哒声。
    radius = round(0.03 * rate)
    start, end = max(lo, boundary - radius), min(hi, boundary + radius)
    level = np.abs(audio[start - 1 : end])
    return (
        start + int(np.argmin(np.maximum(level[:-1], level[1:])))
        if end > start
        else boundary
    )


def split_recurrent_voices(
    candidate: _SpeechCandidate,
    rivals: Sequence[np.ndarray],
    embed_voice: Callable[[np.ndarray, int], np.ndarray],
    engine: EngineConfig,
    config: DecompositionConfig,
) -> list[_SpeechCandidate]:
    """只有当两个嗓音都能独立复现时，才把现有波形切分成两个候选喵。

    返回拆分后的两条轨；证据不足、或某一边时长不够时原样返回 `[candidate]`。
    """
    rate = engine.sample_rate
    analysis_window = max(1, round(engine.embedding_window_seconds * rate))

    def embed(audio: np.ndarray) -> np.ndarray | None:
        """对一小段音频做归一化后求声纹，太轻或出错时返回 `None` 喵。"""
        level = rms_dbfs(audio)
        if level is None or level < config.min_track_rms_dbfs:
            return None
        try:
            normalized = normalize_level(
                audio,
                target_rms_dbfs=engine.target_rms_dbfs,
                peak_ceiling_dbfs=engine.peak_ceiling_dbfs,
            )
            return embed_voice(normalized, rate)
        except (BvrError, OSError, RuntimeError, ValueError):
            return None

    excerpts: list[_Excerpt] = []
    # 每条 clip 按 analysis_window 均分成若干小窗，各算一个声纹。
    for clip, (start, end, _) in enumerate(candidate.clips):
        first, last = round(start * rate), round(end * rate)
        count = max(1, round((last - first) / analysis_window))
        edges = np.linspace(first, last, count + 1).round().astype(int)
        for low, high in pairwise(edges):
            excerpts.append(
                _Excerpt(clip, int(low), int(high), embed(candidate.audio[low:high]))
            )
    centers = _supported_centers(
        excerpts,
        round(rate * max(0.5, config.min_solo_evidence_seconds)),
        rivals,
        engine.match_threshold,
        config.extraction_consistency_margin,
    )
    if centers is None:
        return [candidate]

    # parent 是原候选 embedding 最像的那个中心，另一组就是「多出来的嗓音」。
    parent = int(np.argmax(centers @ candidate.embedding))
    mask = np.zeros(len(candidate.audio), dtype=bool)
    clips: list[list[tuple[float, float, float]]] = [[], []]
    for clip, rows in groupby(excerpts, key=lambda e: e.clip):
        parts = list(rows)
        labels = []
        for part in parts:
            label = parent
            if part.vector is not None:
                scores = centers @ part.vector
                extra = 1 - parent
                # 要同时满足绝对阈值和领先 parent 的 margin，才敢把小窗判给「另一人」。
                if (
                    scores[extra] >= config.extraction_consistency_threshold
                    and scores[extra] - scores[parent]
                    >= config.extraction_consistency_margin
                ):
                    label = extra
            labels.append(label)
        start = parts[0].start
        # 相邻小窗标签不同的位置，用 `_change_sample` 在两个声纹方向上精确定位切点。
        for i, part in enumerate(parts):
            label = labels[i]
            end = part.end
            if i + 1 < len(parts):
                if label == labels[i + 1]:
                    continue
                end = _change_sample(
                    candidate.audio,
                    part,
                    parts[i + 1],
                    centers[label] - centers[1 - label],
                    embed,
                    rate,
                )
            clips[label].append((start / rate, end / rate, candidate.clips[clip][2]))
            if label != parent:
                mask[start:end] = True
            start = end
    children = []
    # 先产出 parent 轨，再产出另一条；任何一条短于 min_speaker_track_seconds 就不拆。
    for label in (parent, 1 - parent):
        duration = sum(end - start for start, end, _ in clips[label])
        if duration < config.min_speaker_track_seconds:
            return [candidate]
        children.append(
            replace(
                candidate,
                audio=np.where(
                    mask if label != parent else ~mask, candidate.audio, 0.0
                ),
                clips=tuple(clips[label]),
                embedding=centers[label],
                origins=(*candidate.origins, "recurrent_voice_split"),
                cluster_id=candidate.cluster_id if label == parent else None,
                cluster_similarity=None,
                competitor_similarity=None,
                # 串扰门控是在拆分前对整个父候选跑的，所以 gate 时长只留给 parent 轨。
                crosstalk_gated_seconds=candidate.crosstalk_gated_seconds
                if label == parent
                else 0.0,
            )
        )
    return children
