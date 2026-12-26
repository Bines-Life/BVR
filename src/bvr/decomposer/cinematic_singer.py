"""用两种处理顺序和重复出现的唱句，找出还没被导出的那首歌喵。"""

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from ..timeline import merge_intervals
from .audio_ops import _embed_engine_bounded
from .cinematic_projection import checked_part, sings
from .music_first_activity import _fit_music_stems
from .soundtrack_gaps import overlap
from .sung_evidence import correlation, scores

# 影视配乐歌手恢复路线的来源标记
ORIGIN = "soundtrack:cinematic_singer"


def _estimates(model, audio, rate):
    """按 4 秒分块、左右各带 2 秒上下文跑模型，返回两路输出喵。"""
    # 循环时间上下文与节目总长无关地限制在固定窗口内
    result = np.empty((2, len(audio)), np.float32)
    for start in range(0, len(audio), 4 * rate):
        end = min(len(audio), start + 4 * rate)
        lo, hi = max(0, start - 2 * rate), min(len(audio), end + 2 * rate)
        result[:, start:end] = model.separate(audio[lo:hi])[:, start - lo : end - lo]
    return result


def _proposals(engine, model, mix, vocal, background, tracks):
    """生成候选唱歌片段，逐个产出 `(偏移, 各部分, 伴奏, singing 分数)` 元组喵。"""
    r = engine.sample_rate
    dialogue, music = _estimates(model, mix, r)
    result = _fit_music_stems(music, *engine._music.separate(music, r))
    if result is None:
        return
    singer, bed, _ = result
    refs = []
    # 以 1.5 秒步长、3 秒窗滑过混音，挑出像唱歌且没被对话/伴奏污染的参考片段
    for lo in range(0, len(mix) - 3 * r + 1, 3 * r // 2):
        sl = slice(lo, lo + 3 * r)
        s = singer[sl]
        if (
            np.linalg.norm(s) < 0.10 * np.linalg.norm(mix[sl])
            or max(abs(correlation(s, x[sl])) for x in (dialogue, bed)) > 0.20
            or not sings(engine, s)
        ):
            continue
        refs.append(
            (lo, _embed_engine_bounded(engine, normalize_level(s), r))
        )
    # 换处理顺序能暴露出不同来源的串音：Spleeter(影视音乐) 与 影视音乐(Spleeter 人声)。
    # 因此要求存在第二句不重叠、但 embedding 相近的唱句才算数
    repeated = [
        lo
        for lo, v in refs
        if any(
            abs(lo - k) >= 3 * r
            and v @ w >= engine.config.music_first_speaker_similarity
            for k, w in refs
        )
    ]
    if not repeated:
        return
    _, reverse = _estimates(model, vocal, r)
    for lo in repeated:
        sl = slice(lo, lo + 3 * r)
        s, v, d = singer[sl], reverse[sl], dialogue[sl]
        # 两种顺序得到的同段人声必须足够一致，否则说明是幻觉
        if correlation(s, v) < 0.45:
            continue
        parts = {}
        for i, t in enumerate(tracks):
            y = checked_part(t[sl], s, v, d)
            if (
                y is not None
                and sings(engine, y)
                and all(sings(engine, half) for half in np.array_split(y, 2))
            ):
                parts[i] = y
        if not parts:
            continue
        bg = checked_part(background[sl], s, v, d)
        if bg is None:
            continue
        total = sum(parts.values(), start=bg)
        if not sings(engine, total):
            continue
        # 同一把声音中途换唱法时，不要把唱歌区间一路延过去
        if all(sings(engine, half) for half in np.array_split(total, 2)):
            yield lo, parts, bg, scores(engine, total)["singing"]


def recover_cinematic_singer(engine, state, mix, tracks, background, song):
    """在音乐重叠段里尝试恢复被藏起来的歌，返回更新后的轨道、背景、歌轨、编辑区间与置信度喵。"""
    r = engine.sample_rate
    out = list(tracks)
    edited = []
    confidence = state.vocal_music_confidence
    # 只处理至少两轨、有音乐区间且路线为 overlap_separation 的情况
    if not (
        len(tracks) >= 2
        and state.music_intervals
        and state.route == "overlap_separation"
    ):
        return out, background, song, edited, confidence
    # 调用方只在没有导出唱歌的项目里启用；混合节目里的纯对话段别白跑模型
    for start in range(0, len(mix), 48 * r):
        end = min(len(mix), start + 48 * r)
        # 这 48 秒窗口内与音乐区间重叠不足 3 秒就跳过
        if sum(overlap(start / r, end / r, a, b) for a, b in state.music_intervals) < 3:
            continue
        lo, hi = max(0, start - 12 * r), min(len(mix), end + 12 * r)
        # 上下文窗口不足 6 秒，或背景能量占比太小，也跳过
        if hi - lo < 6 * r or np.linalg.norm(background[lo:hi]) < 0.12 * np.linalg.norm(
            mix[lo:hi]
        ):
            continue
        if engine._cinematic is None:
            from ..separation.cinematic import CinematicSeparator

            engine._cinematic = CinematicSeparator(engine.models.cinematic)
        proposals = _proposals(
            engine,
            engine._cinematic,
            mix[lo:hi],
            state.vocals_scaled[lo:hi],
            background[lo:hi],
            [t.audio[lo:hi] for t in tracks],
        )
        # 分数高的提案优先，并检查片段落在当前窗口内且不与已编辑区间重叠
        for offset, parts, bg, score in sorted(proposals, key=lambda p: -p[3]):
            a = lo + offset
            b = a + len(bg)
            if not start <= a < end or any(
                overlap(a / r, b / r, x, y) for x, y in edited
            ):
                continue
            sl = slice(a, b)
            fade = np.ones(len(bg), np.float32)
            ramp = np.linspace(0, 1, max(2, round(0.025 * r)), dtype=np.float32)
            fade[: len(ramp)], fade[-len(ramp) :] = ramp, ramp[::-1]
            # 第一次编辑时才拷贝数组，避免没提案时空拷贝整轨
            if not edited:
                background, song = background.copy(), song.copy()
            background[sl] -= bg * fade
            song[sl] += bg * fade
            for i, part in parts.items():
                # 首次改某条轨道时先深拷贝音频，再打上来源标记
                if out[i] is tracks[i]:
                    out[i] = replace(
                        tracks[i],
                        audio=tracks[i].audio.copy(),
                        origins=(*tracks[i].origins, ORIGIN),
                    )
                out[i].audio[sl] -= part * fade
                song[sl] += part * fade
            edited.append((a / r, b / r))
            confidence = max(confidence, score)
    return out, background, song, merge_intervals(edited), confidence
