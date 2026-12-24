"""把分离器在 dialogue 总线上输出的结果，跟混音里已经找到的波形对上号喵。"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np

from .context import _DecomposerContext
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _distinct_voices, _simultaneous, _speech_excerpts
from .sung_evidence import correlation
from .types import _SpeechCandidate

# 这些候选的来源标记：立体声路线在歌曲上叠着的对话总线上做出来的
ORIGIN = "stereo:dialogue_over_song"


def guided_window(
    engine: _DecomposerContext, dialogue: np.ndarray, guides: list[_SpeechCandidate]
) -> dict[int, _SpeechCandidate] | None:
    """用已有 guide 候选给 dialogue 总线上的分离结果做对齐，成功时返回 guide 序号到候选的映射喵。

    任何一步校验不过（通道数不对、affinity 不够、身份冲突、两路其实同源）都直接返回 None。
    """
    # 没有 guide 或者压根没有 blind separator 就没法做引导，直接放弃
    if not guides or engine._blind_separator is None:
        return None
    # 分离器输出按列堆叠成 (样本, 通道)；形状必须是 3 路且全为有限值，否则不信
    raw = np.column_stack(engine._blind_separator.separate(dialogue)).astype(np.float64)
    if raw.shape != (len(dialogue), 3) or not np.all(np.isfinite(raw)):
        return None
    # 最小二乘求混合增益；rank 太低说明几路输出线性相关，分不出独立声源
    gains, _, rank, _ = np.linalg.lstsq(raw, dialogue, rcond=None)
    if rank < 2:
        return None
    images = (raw * gains).T.astype("float32")
    total = np.linalg.norm(dialogue)
    grouped: dict[int, list[np.ndarray]] = {}
    for source in images:
        # 能量不到总线 10% 的弱分量直接丢掉，多半是分离残留
        if np.linalg.norm(source) < 0.10 * total:
            continue
        affinity = np.array([correlation(source, g.audio) for g in guides])
        order = np.argsort(affinity)
        best = int(order[-1])
        # 最高相关低于 0.48，或跟第二名只差不到 0.16，都说明配不准，宁可整窗作废
        if affinity[best] < 0.48 or (
            len(order) > 1 and affinity[best] - affinity[order[-2]] < 0.16
        ):
            return None
        grouped.setdefault(best, []).append(source)
    # 归出来的说话人数为 0 或超过配置上限都异常
    if not 1 <= len(grouped) <= engine.config.max_speakers:
        return None
    # 旧 track 自己可能就合并了两个真实说话人，别拿它当理由把总线上已经独立验证过的人压扁喵。
    for parts in grouped.values():
        if len(parts) == 1:
            continue
        previous: list[_SpeechCandidate] = []
        for z in parts:
            probe = engine._analyze_candidate(z, ORIGIN)
            if probe is None:
                return None
            for p in previous:
                if (
                    p.embedding @ probe.embedding
                    < engine._engine_config.match_threshold
                ):
                    return None
            previous.append(probe)
    ordered = sorted(grouped)
    # 同一个 guide 下的多路分量先相加，再统一投影回 speech，保证各人只拿属于自己的部分
    signals = project_speech(
        dialogue,
        [sum(grouped[k], start=np.zeros_like(dialogue)) for k in ordered],
        engine.sample_rate,
    )
    result = []
    for i, z in zip(ordered, signals, strict=True):
        g = guides[i]
        c = engine._analyze_candidate(z, ORIGIN)
        if c is None:
            return None
        # 补回淡入淡出边缘，避免切窗处被硬切；身份必须跟原 guide 一致
        c = _restore_turn_edges(c, z, engine.sample_rate, engine.config.fade_ms)
        engine._assign_known_identities([c])
        if g.speaker_id and g.speaker_id != c.speaker_id:
            return None
        result.append(
            replace(
                c,
                origins=(
                    ORIGIN,
                    "sepformer:spatial_dialogue_guides",
                    *(f"guide:{o}" for o in g.origins),
                ),
            )
        )
    # 任意两路都不许是同一个声音；若时间上重叠，还要再拿 speech 片段做一次独立声纹区分
    for a, b in combinations(result, 2):
        if a.embedding @ b.embedding >= engine._engine_config.match_threshold or (
            a.speaker_id and a.speaker_id == b.speaker_id
        ):
            return None
        if _simultaneous(a.audio, b.audio, engine.sample_rate):
            v, w = _speech_excerpts(engine, a), _speech_excerpts(engine, b)
            if (
                v is None
                or w is None
                or not _distinct_voices(
                    v,
                    w,
                    engine._engine_config.match_threshold,
                    engine.config.extraction_consistency_margin,
                )
            ):
                return None
    # 按 guide 序号排好的结果映射；zip 用了 strict，长度对不上会直接报错
    return dict(zip(ordered, result, strict=True))
