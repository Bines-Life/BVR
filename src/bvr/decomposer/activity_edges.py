"""把被 VAD 裁掉、但确实观测到的语音样本捞回来，静音空洞可不会顺手填上喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .edge_prompts import supported_events
from .residual_witness import explains_mixture
from .role_context import speech_role
from .sung_evidence import correlation
from .types import _SpeechCandidate

# 裁剪修复的来源标记，提示这条音频是经跨视图验证后补回来的
ORIGIN = "sepformer:verified_crop_repair"
# 短事件被确认后追加的来源标记
PROMPT_ORIGIN = "voxlock:short_event_confirmed"


def _repeatable(signal, views, index, lo, hi):
    """在多个分离视图里检查同一段 `signal[lo:hi]` 是否都可复现，返回布尔值喵。"""
    z = signal[lo:hi]
    norm = np.linalg.norm(z)
    # 能量太低的片段当作静音噪声直接否掉
    if norm < 1e-6:
        return False
    return all(
        correlation(z, v[index, lo:hi]) >= 0.86
        and 0.60 * norm <= np.linalg.norm(v[index, lo:hi]) <= 1.6 * norm
        for v in views
    )


def _gaps(z, clips, rate):
    """找出活跃但不在任何已确认 clip 内的空隙，返回 `(起, 止)` 采样下标列表喵。"""
    # 能量只负责把候选区域挑出来，并不代表这段就归谁；归属要另行验证
    on = np.zeros(len(z), dtype=bool)
    for a, b in _frame_activity_intervals(
        z,
        rate,
        frame_ms=40,
        hop_ms=10,
        relative_floor_db=28,
        absolute_floor_dbfs=-52,
        min_duration_seconds=0.05,
        merge_gap_seconds=0.04,
    ):
        on[round(a * rate) : round(b * rate)] = True
    # 已有 clip 覆盖的范围排除掉，只看被裁掉的洞
    for a, b, _ in clips:
        on[round(a * rate) : round(b * rate)] = False
    edges = np.diff(np.r_[False, on, False].astype(int))
    return [
        (int(a), int(b))
        for a, b in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        # 空隙长度限制在 50ms～650ms，太短太长都不算被裁掉的词
        if 0.05 * rate <= b - a <= 0.65 * rate
    ]


def propose_edges(
    engine: _DecomposerContext,
    mix: np.ndarray,
    sources: list[np.ndarray],
    parts: list[_SpeechCandidate],
    views: list[np.ndarray],
    *,
    contextual: bool = False,
) -> list[_SpeechCandidate] | None:
    """尝试修复被 VAD 裁掉的语音边缘；无可行修复或校验不过时返回 None 喵。"""
    rate = engine.sample_rate
    n = len(mix)
    fade = round(engine.config.fade_ms * rate / 1000)
    # 只在 2～3 个说话人、关闭说话人数指定、且各阶段均已初始化的条件下启用
    if (
        len(parts) not in (2, 3)
        or len(views) < 3
        or engine.config.num_speakers != -1
        or engine._diarizer is None
        or engine._semantic is None
        or engine._music_first_state is not None
        or any(not c.clips for c in parts)
    ):
        return None
    residual = mix - sum((c.audio for c in parts), start=np.zeros_like(mix))
    signals = np.stack(sources)
    # 残差能量太小，说明没漏掉什么，不必瞎折腾
    if np.linalg.norm(residual) < 0.025 * np.linalg.norm(mix):
        return None
    events = []
    affected = [
        (i, z, c)
        for i, (z, c) in enumerate(zip(sources, parts, strict=True))
        # 分离源与最终 clip 音频差得够多的才算被裁剪影响
        if np.linalg.norm(z - c.audio) >= 0.035 * np.linalg.norm(z)
    ]
    for i, z, c in affected:
        for lo, hi in _gaps(z, c.clips, rate):
            word = z[lo:hi]
            # 能量占比、跨视图复现、与残差相关三项都要过，才敢提议
            if (
                np.linalg.norm(word) < 0.045 * np.linalg.norm(z)
                or not _repeatable(z, views, i, lo, hi)
                or correlation(word, residual[lo:hi]) < 0.65
            ):
                continue
            events.append((i, lo, hi))
    confirmed = supported_events(engine, mix, signals, parts, events)
    result = list(parts)
    for i, z, c in affected:
        spans = [(a, b) for a, b, _ in c.clips]
        additions = [
            (lo / rate, hi / rate) for owner, lo, hi in confirmed if owner == i
        ]
        changed = bool(additions)
        spans.extend(additions)
        spans = merge_intervals(spans)
        audio = (
            _fade_regions(z, rate, spans, fade_ms=engine.config.fade_ms)
            if changed
            else c.audio.copy()
        )
        # 已确认语音区间正好贴着录音边界时，这条边界并不是过渡到静音，
        # 只凭局部跨视图支持撤掉人为加上的斜坡；内部切口处的淡入淡出保持不动
        for a, b in spans:
            start, end = round(a * rate), round(b * rate)
            width = min(fade, (end - start) // 2)
            for lo, hi in (
                (0, width) if start == 0 else (0, 0),
                (n - width, n) if end == n else (0, 0),
            ):
                if hi <= lo:
                    continue
                loss = z[lo:hi] - audio[lo:hi]
                if np.linalg.norm(loss) > 0.025 * np.linalg.norm(z) and _repeatable(
                    z, views, i, max(0, lo - width), min(n, hi + width)
                ):
                    audio[lo:hi] = z[lo:hi]
                    changed = True
        if changed:
            result[i] = replace(
                c,
                audio=audio,
                clips=tuple((a, b, c.confidence) for a, b in spans),
                origins=(*c.origins, ORIGIN, PROMPT_ORIGIN)
                if additions
                else (*c.origins, ORIGIN),
            )
    # 完全没改动任何候选，就返回 None 让上层走原路径
    if all(a is b for a, b in zip(parts, result, strict=True)):
        return None
    final = np.stack([c.audio for c in result])
    rem = mix - final.sum(0)
    # 收尾三重校验：残差不能变大、混音要能被解释、每轨都得是语音
    if (
        np.linalg.norm(rem) > 0.9 * np.linalg.norm(residual)
        or not explains_mixture(mix, final, rate)
        or not all(speech_role(engine, s, contextual=contextual) for s in final)
    ):
        return None
    return result
