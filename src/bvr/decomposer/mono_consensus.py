"""只有当独立验证过的源能解释掉残留时，才重试未解决的单声道语音喵。

先走常规的源恢复，成功后再尝试拆“两条 guide 其实挤了一个人”的情况；
常规恢复失败且允许的话，再走子集恢复兜底。
"""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np

from ..errors import BvrError
from .activity_edges import ORIGIN as EDGE_ORIGIN
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .context import _DecomposerContext
from .contextual_dialogue import contextual_dialogue
from .crowded_dialogue import crowded_dialogue
from .direct_sources import source_proposals
from .four_dialogue import recover_four
from .fragment_groups import reassemble
from .fragment_remix import verified_fragment_remix, verified_fragment_triplet
from .guide_coverage import accounted_speech
from .independent_speech import ORIGIN
from .music_first_turns import _signal_residual_ratio
from .overlap_complement import recover_complement, retry_quiet_overlap
from .pair_refresh import propose_pair, refresh_pair
from .prompted_speech import ORIGIN as PROMPTED_ORIGIN
from .residual_triple import ORIGIN as RESIDUAL_ORIGIN
from .residual_windows import ORIGIN as PHRASE_ORIGIN
from .residual_windows import contains_two_voices
from .role_context import ORIGIN as CONTEXT_ORIGIN
from .subset_progress import _PulseFailure
from .subset_recovery import recover_subsets
from .sung_evidence import consistent_role, correlation
from .trio_challenge import challenge_trio
from .types import _SpeechCandidate
from .wideband_dialogue import verified_render, wideband_dialogue
from .wideband_merge import split_verified_pair


def recover_mono(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """单声道重试的入口：常规恢复 → 拆分已证实的一对 guide → 子集恢复喵。

    返回 (新候选列表, 残差) 或 None；拆分分支的异常只记录、不向外抛。
    """
    try:
        normal = _recover_sources(engine, x, old, residual)
    except _PulseFailure as exc:
        # 已离开模型失败的降级范围。保持宿主回调或任务取消的原异常对象。
        raise exc.error from None
    guides, rem = normal if normal is not None else (old, residual)
    # 残差很小可能意味着两个真实声音共用了一条输出。要等常规恢复跑完、
    # 另一路 WAV 能原样保留之后，才去拆那条 guide。
    if len(guides) == 2 and (
        normal is not None or np.linalg.norm(rem) < 0.30 * np.linalg.norm(x)
    ):
        try:
            split = split_verified_pair(engine, x, guides, rem)
            if split is not None:
                return split
        except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
            pass
    if normal is not None or not engine.config.refine_crowded_speech:
        return normal
    return recover_subsets(engine, x, old)


def recover_verified_pair(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """仅在整组恢复、轮次和额外说话人拆分均未采用时，复核已输出的两人。"""
    if len(old) != 2:
        return None
    norm = float(np.linalg.norm(x))
    ratio = float(np.linalg.norm(residual)) / max(norm, 1e-12)
    try:
        pair = propose_pair(engine, x, old, residual, norm, ratio)
        if pair is None:
            return None
        aligned = _align_replacement(
            engine, x, old, pair, ratio, norm, recovered_triple=False
        )
        if aligned is None:
            return None
        return refresh_pair(engine, x, old, aligned[0], residual, ratio, norm)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None


def _recover_sources(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """按各条独立恢复链路依次找新源，第一条通过 `_accept` 的结果胜出。

    配置不满足、音频太短或缺模型时直接 None；否则依次试源提案、片段重混、
    上下文对话、宽带对话、四人恢复和拥挤对话喵。
    """
    cfg = engine.config
    rate = engine.sample_rate
    # 音乐优先模式、指定人数、连续 stem 等特殊配置不归这条路管
    if (
        engine._music_first_state is not None
        or cfg.num_speakers != -1
        or cfg.max_speakers < 2
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or engine._blind_separator is None
        or engine._semantic is None
        or len(x) < 2 * rate
    ):
        return None
    norm = float(np.linalg.norm(x))
    old_ratio = float(np.linalg.norm(residual)) / max(1e-12, norm)
    # 残差还占三成以上且旧候选不超过 3 条，才算“常规重试”场景
    usual_retry = old_ratio >= 0.30 and len(old) <= 3
    if norm < 1e-7:
        return None
    try:
        if len(old) == 1 and 0.18 <= old_ratio < 0.30:
            return retry_quiet_overlap(engine, x, old, residual)
        if (
            not usual_retry
            and len(old) < 3
            and not (
                len(old) == 2
                and cfg.max_speakers >= 3
                and contains_two_voices(engine, old)
            )
        ):
            return None
        minimum = max(2, len(old)) if usual_retry else 2
        views = None
        if consistent_role(engine, x, "speech"):
            for candidates, observations in source_proposals(
                engine, x, old, minimum, allow_fragments=len(old) >= 3
            ):
                if observations is not None:
                    views = observations
                if not candidates:
                    continue
                try:
                    accepted = _accept(
                        engine, x, old, candidates, old_ratio, usual_retry, norm
                    )
                except (
                    BvrError,
                    RuntimeError,
                    ValueError,
                    OSError,
                    np.linalg.LinAlgError,
                ):
                    continue
                if accepted is not None:
                    if usual_retry and len(old) == 3:
                        return (
                            challenge_trio(
                                engine, x, old, residual, candidates, accepted
                            )
                            or accepted
                        )
                    return accepted
                # 两条候选 + 多于两条旧 guide 时，试试片段重混
                if views and len(candidates) == 2 and len(old) > 2:
                    joined = verified_fragment_remix(engine, x, old, views)
                    if joined is not None:
                        return joined
        if views and len(old) >= 4:
            triplet = verified_fragment_triplet(engine, x, old, views)
            if triplet is not None:
                return triplet
        if usual_retry:
            candidates = contextual_dialogue(engine, x, old, views)
            if candidates:
                accepted = _accept(
                    engine, x, old, candidates, old_ratio, usual_retry, norm
                )
                if accepted is not None:
                    return accepted
            candidates = wideband_dialogue(engine, x, old, views)
            if candidates:
                accepted = _accept(
                    engine, x, old, candidates, old_ratio, usual_retry, norm
                )
                # 宽带对话还得过一遍渲染级验证才放行
                if accepted is not None and verified_render(
                    engine, x, accepted[0], old
                ):
                    return accepted
        multi = recover_four(engine, x, old)
        if multi is None:
            multi = crowded_dialogue(engine, x, old)
        if multi is not None or not views:
            return multi
        # 原有的整组替换均失败时，复用已有分离观测，只补一位能独立验证的说话人。
        return recover_complement(engine, x, old, views)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None


def _accept(engine, x, old, candidates, old_ratio, usual_retry, norm):
    """校验候选能否替换旧 guide：覆盖、顺序、残差比例和来源标记都要过关喵。

    候选数少于旧 guide 时转交 `reassemble`；否则保持旧的命名和槽位顺序，
    必要时逐条保留已隔离好的旧波形，最后返回 (结果列表, 残差) 或 None。
    """
    if len(candidates) < len(old):
        return reassemble(engine, x, old, candidates, old_ratio)
    recovered_triple = len(candidates) == 3 and any(
        RESIDUAL_ORIGIN in c.origins or PHRASE_ORIGIN in c.origins for c in candidates
    )
    # 非“常规重试”场景下，只有确实救回了三人的情况才继续
    if not usual_retry and not recovered_triple:
        return None
    return _align_replacement(
        engine, x, old, candidates, old_ratio, norm, recovered_triple=recovered_triple
    )


def _align_replacement(engine, x, old, candidates, old_ratio, norm, *, recovered_triple):
    """按现有轨序对齐替代组，核对覆盖，保留可靠的原轨，再复算实际残差。"""
    rate = engine.sample_rate
    empty = np.zeros_like(x)
    if not accounted_speech(old, candidates, empty, empty, rate):
        return None
    # 保留 gallery 身份和可靠的旧槽位顺序。旧的混合 guide 只用来排顺序，
    # 绝不能拿它当“谁是源、有几个源”的投票依据喵。
    affinity = np.array(
        [[correlation(g.audio, c.audio) for c in candidates] for g in old]
    )
    orders = [
        indices
        for indices in permutations(range(len(candidates)), len(old))
        if all(
            g.speaker_id is None or g.speaker_id == candidates[i].speaker_id
            for g, i in zip(old, indices, strict=True)
        )
    ]
    if not orders:
        return None
    order = max(orders, key=lambda ids: sum(affinity[j, i] for j, i in enumerate(ids)))
    result = [
        candidates[i]
        for i in (*order, *(k for k in range(len(candidates)) if k not in order))
    ]
    # 只缺第二、第三个人时，已经隔离得很干净的旧说话人可以逐字节保留，
    # 前提是两份估计在这条隔离波形上一致喵。
    if not recovered_triple:
        for j, i in enumerate(order):
            g, c = old[j], result[j]
            others = [
                abs(correlation(g.audio, o.audio))
                for k, o in enumerate(result)
                if k != j
            ]
            if (
                # 留下的要是真正通过上下文检查的那批波形，别换掉它们
                CONTEXT_ORIGIN not in c.origins
                and EDGE_ORIGIN not in c.origins
                and affinity[j, i] > 0.955
                and max(others, default=0) < 0.13
                and _signal_residual_ratio(c.audio, g.audio) < 0.30
                and g.speaker_id == c.speaker_id
            ):
                result[j] = replace(
                    g,
                    origins=tuple(
                        dict.fromkeys((*g.origins, "retained_consensus_guide"))
                    ),
                )
    rem = x - sum((c.audio for c in result), start=np.zeros_like(x))
    ratio = float(np.linalg.norm(rem)) / norm
    # 残差比例上限：三人恢复放宽到 min(0.18, 旧比例+0.025)，普通场景是
    # 旧比例的 62%；而且结果里至少要有条带独立来源标记的候选。
    if (
        ratio > 0.25
        or ratio
        > (min(0.18, old_ratio + 0.025) if recovered_triple else 0.62 * old_ratio)
        or not any(
            any(
                o in c.origins
                for o in (
                    ORIGIN,
                    PROMPTED_ORIGIN,
                    ACTIVITY_ORIGIN,
                    RESIDUAL_ORIGIN,
                    PHRASE_ORIGIN,
                )
            )
            for c in result
        )
    ):
        return None
    return result, rem
