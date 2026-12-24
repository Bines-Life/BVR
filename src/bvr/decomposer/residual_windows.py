"""长录音仍然混在一起时，对局部片段套用同一套来源校验喵。"""

from __future__ import annotations

from math import ceil

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .activity_evidence import confirms_activity
from .fragment_evidence import single_voices
from .guide_coverage import accounted_speech
from .phrase_assignment import join_phrases, phrase_blocks, phrase_order
from .phrase_fusion import refine_phrase
from .residual_witness import explains_mixture
from .shift_consensus import one_dominant_stream
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role

# 逐短语校验过的候选来源标记
ORIGIN = "sepformer:verified_speech_phrases"


def contains_two_voices(engine, tracks) -> bool:
    """在同一窗口里找“某条输出确实同时含两个反复出现的槽位”的正面证据喵。"""
    diarizer = engine._diarizer
    if not tracks or diarizer is None:
        return False
    rate, n = engine.sample_rate, len(tracks[0].audio)
    # 窗口最长 8 秒，每步滑 6 秒
    width = min(8 * rate, n)
    for lo in np.linspace(0, n - width, 1 + ceil((n - width) / (6 * rate))).astype(int):
        xs = [normalize_level(c.audio[lo : lo + width]) for c in tracks]
        both = np.ones(len(xs), dtype=bool)
        # 两个错开 0.8 秒的偏移都要同意，避免单次 diarization 抖动造成误判
        for offset in (0, round(0.8 * rate)):
            data = diarizer.local_activity(xs, offset)
            if data is None:
                return False
            labels, _, hop = data
            times = np.sort(labels.sum(axis=1) * hop, axis=1)
            if times.shape[1] < 2:
                return False
            # 第二长的槽位时间要 >= max(0.32 秒, 最长槽位的 12%)，说明第二个人不是一闪而过
            both &= times[:, -2] >= np.maximum(0.32, 0.12 * times[:, -1])
            if not both.any():
                break
        if both.any():
            return True
    return False


def retry_phrases(engine, x, guides, initial, separate_short):
    """按短语分块重试分离，要求至少有一个三人块做参考、所有块能拼成一致的候选喵。"""
    # 同样只在人数未定、允许 3 人、guide 与 initial 都不超过 2 个时尝试
    if (
        len(guides) > 2
        or len(initial or []) >= 3
        or engine.config.max_speakers < 3
        or engine.config.num_speakers != -1
        or engine._diarizer is None
    ):
        return None
    try:
        blocks = phrase_blocks(x, engine.sample_rate)
        if not blocks:
            return None
        # 已有两个候选且残差很小、又不含两个声音时，没什么可捞的，直接放弃
        if initial and len(initial) == 2:
            rem = x - initial[0].audio - initial[1].audio
            if np.linalg.norm(rem) < 0.20 * np.linalg.norm(
                x
            ) and not contains_two_voices(engine, initial):
                return None
        groups = []
        old_per_phrase = []
        for lo, hi in blocks:
            z = x[lo:hi]
            local, _, _ = engine._extract_conventional_speech_tracks(z)
            for parts, views in separate_short(engine, z, local, 2):
                # 分离没给出两路，但只有一个主导流时，也可以把整块当单人候选
                if not parts and views and one_dominant_stream(views, z):
                    c = engine._analyze_candidate(z, ORIGIN)
                    if c is not None:
                        parts = [
                            _restore_turn_edges(
                                c, z, engine.sample_rate, engine.config.fade_ms
                            )
                        ]
                        engine._assign_known_identities(parts)
                if parts and _explains_block(engine, z, local, parts):
                    groups.append(parts)
                    old_per_phrase.append(local)
                    break
            else:
                # 这个短语没有任何一组分离能解释它，整体作废
                return None
        # 必须有一个三人块当真值参考，不然没法给各短语的说话人排序
        reference = next((g for g in groups if len(g) == 3), None)
        if reference is None:
            return None
        found = join_phrases(engine, x, blocks, groups, ORIGIN, reference)
        if not found:
            return None
        # 挑出单独听不像 single voice 的候选，它们可能藏了第二个人
        disputed = {
            i for i, c in enumerate(found) if not single_voices(engine, [c.audio])
        }
        if not disputed:
            return found
        # 短片段里听着干净的估计，放到更长上下文里可能暴露第二个说话人。
        # 只重新估计这些 track，并且要验证实际拼出来的混合结果。
        revised = []
        changed = False
        for (lo, hi), parts, local in zip(blocks, groups, old_per_phrase, strict=True):
            order = phrase_order(engine, parts, reference)
            if order is None:
                return None
            # affected 是这块里对应到有争议 track 的局部下标
            affected = {i for i, k in enumerate(order) if k in disputed}
            newer = refine_phrase(engine, x[lo:hi], parts, affected)
            # 修正后说话人顺序必须不变，且仍能解释该块，否则宁可不要
            if newer is not None:
                if phrase_order(
                    engine, newer, reference
                ) != order or not _explains_block(engine, x[lo:hi], local, newer):
                    return None
                parts = newer
                changed = True
            revised.append(parts)
        if changed:
            found = join_phrases(engine, x, blocks, revised, ORIGIN, reference)
            if found and single_voices(engine, [c.audio for c in found]):
                return found
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        # 数值或音频处理异常都视为本轮失败
        pass
    return None


def _explains_block(engine, z, local, parts):
    """判断一组候选能否解释该短语：身份不模糊、能重建混音、角色对、不占新 speech，且 activity 通过喵。"""
    signals = [c.audio for c in parts]
    empty = np.zeros_like(z)
    # 多路时靠 confirms_activity 联合确认，单路时退而求其次用 single_voices
    return (
        not any(c.identity_ambiguous for c in parts)
        and explains_mixture(z, np.stack(signals), engine.sample_rate)
        and all(consistent_role(engine, s, "speech") for s in signals)
        and accounted_speech(local, parts, empty, empty, engine.sample_rate)
        and (
            confirms_activity(engine, z, signals, parts)
            if len(parts) > 1
            else single_voices(engine, signals)
        )
    )
