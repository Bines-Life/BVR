"""检查被误导出到对白轨道里的未标注演唱喵。发现后把属于演唱者的能量搬回 song 轨。"""

from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .soundtrack_consensus import consensus_turn
from .soundtrack_cues import spoken_cues, voice_activity
from .soundtrack_pair import competing_song
from .sung_evidence import correlation


def find_missed_song(engine, state, mix, tracks, song):
    """在语音区间里找漏掉的演唱并搬到 `song`，返回 `(轨道列表, song, 接受区间, 活跃区间, 平均置信度)`喵。"""
    rate = engine.sample_rate
    # 少于两条轨道就谈不上“互相错拿角色”，直接返回。
    if len(tracks) < 2:
        return tracks, song, [], [], 0.0
    out = list(tracks)
    accepted = []
    activity = []
    confidence = []
    cues = None
    for a, b in merge_intervals(state.speech_intervals, max_gap_seconds=0.18):
        # 每段切成不超过 8 秒的块，逐块验证喵。
        for l, h in pairwise(np.linspace(a, b, ceil((b - a) / 8) + 1)):
            # 太短的块证据不够；块内还得有“像歌又有音乐”的帧才值得查。
            if h - l < 2.5 or not any(
                min(h, f.end) > max(l, f.start)
                and dict(f.scores).get("singing", 0) > 0.04
                and dict(f.scores).get("music", 0) > 0.65
                for f in state.mixture_frames
            ):
                continue
            lo, hi = round(l * rate), round(h * rate)
            sl = slice(lo, hi)
            v = state.vocals_scaled[sl]
            # 只有至少两条、至多三条轨道在这个窗口里有明显能量，才可能是角色混淆。
            active = [
                i
                for i, t in enumerate(out)
                if np.linalg.norm(t.audio[sl]) > 0.12 * np.linalg.norm(v)
            ]
            if not 2 <= len(active) <= 3:
                continue
            if cues is None:
                cues = spoken_cues(engine, tracks)
            result = consensus_turn(engine, mix, v, lo, hi, cues, known_song=False)
            if result is None:
                continue
            owner, voice, singer, score = result
            if owner not in active:
                continue
            # 在每条活跃轨道里按“竞争演唱”掩码抽出歌手成分，汇总起来核对一次喵。
            moved = [
                _fade_regions(
                    competing_song(out[i].audio[sl], voice, singer),
                    rate,
                    [(0, len(v) / rate)],
                    fade_ms=engine.config.fade_ms,
                )
                for i in active
            ]
            transfer = sum(moved)
            # 汇总结果要真的像演唱者、而不像对白本人，否则宁可不搬。
            if (
                np.linalg.norm(transfer) < 0.15 * np.linalg.norm(v)
                or correlation(transfer, singer) < 0.78
                or abs(correlation(transfer, voice)) > 0.28
            ):
                continue
            for i, z in zip(active, moved, strict=True):
                audio = out[i].audio.copy()
                audio[sl] -= z
                origins = [*out[i].origins, "soundtrack:role_consensus"]
                if (
                    i != owner
                    and not out[i].speaker_id
                    and correlation(out[i].audio[sl], singer) > 0.93
                    and abs(correlation(out[i].audio[sl], voice)) < 0.15
                    and np.linalg.norm(audio) < 0.15 * np.linalg.norm(out[i].audio)
                ):
                    # 这条轨道整个都跟着已确认的演唱者，只有在段落外还有哪怕很轻的
                    # 独立人声时才留下它喵。
                    outside = audio.copy()
                    outside[sl] = 0
                    if np.linalg.norm(outside) < 0.025 * np.linalg.norm(
                        out[i].audio
                    ) and not voice_activity(engine, outside):
                        origins.append("soundtrack:only_singer")
                out[i] = replace(
                    out[i],
                    audio=audio,
                    origins=tuple(dict.fromkeys(origins)),
                )
            song[sl] += transfer
            accepted.append((float(l), float(h)))
            # 置信度按区间时长加权，后面再除以总时长得到均值。
            confidence.append(score * (h - l))
            activity.extend(
                (float(l + s), float(l + e))
                for s, e in _frame_activity_intervals(transfer, rate)
            )
    return (
        out,
        song,
        accepted,
        activity,
        sum(confidence) / max(1e-9, sum(b - a for a, b in accepted)),
    )
