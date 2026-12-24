"""分别在去掉伴奏、保留混音两种条件下验证每位说话人喵。"""

from __future__ import annotations

import numpy as np

from .activity_evidence import activity_window, confirms_activity
from .context import _DecomposerContext
from .fragment_evidence import single_voices
from .shift_consensus import one_dominant_stream, separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role, sung_confidence
from .types import _SpeechCandidate
from .vocal_bus_evidence import matches_observation, quiet_mask, speaker_order

# 这条路线的 origin 标签，表示结果来自 spleeter 分离并经 vocal 验证
ORIGIN = "spleeter:verified_vocal_dialogue"


def dialogue_window(
    engine: _DecomposerContext, mix: np.ndarray, dry: np.ndarray
) -> list[_SpeechCandidate] | None:
    """从 ``dry``（和人声分离结果相关的信号）里取回可验证的对白候选。

    先确认 ``dry`` 确实是语音，再做活动窗口分离；两个分支都拿不到就转交 ``_from_mix`` 喵。
    """
    rate = engine.sample_rate
    # dry 首先得被判定为语音角色，否则连进入后续流程的资格都没有
    if not consistent_role(engine, dry, "speech"):
        return None
    dv = separation_views(engine, dry)
    parts = activity_window(engine, dry, dv, 2)
    # 活动窗口没分出多人、且 dry 上也没有单一主导流时，退回直接从 mix 取证
    if not parts and not one_dominant_stream(dv, dry):
        return _from_mix(engine, mix, dry, dv)
    raw = separation_views(engine, mix)
    if parts:
        # 已经分出的 parts 身份必须明确，且要能被 mix 的观测匹配上
        if any(c.identity_ambiguous for c in parts):
            return None
        if not matches_observation(mix, parts, raw, rate):
            return None
        signals = [c.audio for c in parts]
        return parts if confirms_activity(engine, mix, signals, parts) else None
    # 只剩 single speaker 的情况：mix 和 dry 都得是单主导流
    if not one_dominant_stream(raw, mix) or not single_voices(engine, [dry]):
        return None
    c = engine._analyze_candidate(dry, ORIGIN)
    if c is None:
        return None
    only = [_restore_turn_edges(c, dry, rate, engine.config.fade_ms)]
    engine._assign_known_identities(only)
    # 单人结果也不允许身份存疑
    return None if only[0].identity_ambiguous else only


def _from_mix(
    engine: _DecomposerContext,
    mix: np.ndarray,
    dry: np.ndarray,
    dry_views: list[np.ndarray],
) -> list[_SpeechCandidate] | None:
    """备用路径：在 ``dry`` 上分离，再拿 ``mix`` 的实际活动窗口逐一核对身份。

    成功时返回人数、顺序、身份都对得上的候选列表；任一环节对不上就返回 ``None`` 喵。
    """
    # 轻伴奏相减可能改变安静边界处的 speech 标签，
    # 所以必须在原始 mix 上另起一组完全验证过的说话人。
    rate = engine.sample_rate
    # 只枚举 2 人（或 3 人，如果 max_speakers 允许）两种人数的分组
    groups = {
        n: stable_groups(dry_views, dry, n, rate)
        for n in range(2, min(3, engine.config.max_speakers) + 1)
    }
    if not any(groups.values()):
        return None
    observed = activity_window(engine, mix, separation_views(engine, mix), 2)
    # mix 上观测到的活动窗口必须存在且身份明确，否则没有对照基准
    if not observed or any(c.identity_ambiguous for c in observed):
        return None
    raw = np.stack([c.audio for c in observed])
    for group in groups.get(len(observed), []):
        sources = project_speech(dry, list(group), rate)
        # 用说话人顺序作为对齐依据，顺序对不上就换一个分组
        order = speaker_order(raw, np.stack(sources), rate)
        if order is None:
            continue
        parts = []
        for z in sources:
            c = engine._analyze_candidate(z, "sepformer:mix_activity_checked")
            # 分析失败，或这段更像歌声，整组作废
            if c is None or sung_confidence(engine, z):
                break
            c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
            # 处理后的片段要么本身是语音，要么原始 z 是语音且 quiet_mask 成立
            if not consistent_role(engine, c.audio, "speech") or not (
                quiet_mask(z, c.audio, rate) or consistent_role(engine, z, "speech")
            ):
                break
            parts.append(c)
        # 数量必须和 observed 一致，少一个都不算这组成功
        if len(parts) != len(observed):
            continue
        signals = [c.audio for c in parts]
        # 处理完的片段顺序还得和最初的项目顺序一致
        if speaker_order(raw, np.stack(signals), rate) != order:
            continue
        # dry 和 mix 两边都要通过活动性确认
        if not all(confirms_activity(engine, z, signals, parts) for z in (dry, mix)):
            continue
        engine._assign_known_identities(parts)
        # 每条的身份都必须明确，并且和 mix 观测到的说话人一一对应
        if all(
            not parts[j].identity_ambiguous and parts[j].speaker_id == c.speaker_id
            for c, j in zip(observed, order, strict=True)
        ):
            return parts
    return None
