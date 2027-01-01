"""在 speech stem 与 singing stem 之间执行已验证的局部搬运喵。"""

from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _embed_engine_bounded, _fade_regions
from .interjection_identity import keep_reader_bursts
from .soundtrack_consensus import consensus_turn
from .soundtrack_cues import prompted_part, spoken_cues, voice_activity
from .soundtrack_interjection import recover_interjection, transfer_interjection
from .soundtrack_pair import competing_song, separate_roles
from .soundtrack_repeat import remaining_words
from .soundtrack_residual import restore_projection
from .sung_evidence import correlation, scores


def _regions(song, tracks, length, rate):
    """把 song 区间向两侧扩 2.5 秒后切成不超过 8 秒的小窗，逐个 yield 样本范围与当前角色。"""
    # 在边界处并入所有 song 与 clip 的起止点，保证小窗不跨过任何角色变化。
    near = merge_intervals(
        [(max(0, s - 2.5), min(length / rate, e + 2.5)) for s, e in song]
    )
    for a, b in near:
        edges = {a, b}
        for s, e in [*song, *[(s, e) for t in tracks for s, e, _ in t.clips]]:
            edges.update(k for k in (s, e) if a < k < b)
        for s, e in pairwise(sorted(edges)):
            # 短于 0.6 秒的碎片窗口没有统计意义，跳过。
            if e - s < 0.6:
                continue
            # 每窗不超过 8 秒，取中点判断该窗是否在 song 里、覆盖哪些 track。
            for lo, hi in pairwise(np.linspace(s, e, ceil((e - s) / 8) + 1)):
                mid = (lo + hi) / 2
                yield (
                    round(lo * rate),
                    round(hi * rate),
                    any(x <= mid < y for x, y in song),
                    [
                        i
                        for i, t in enumerate(tracks)
                        if any(x <= mid < y for x, y, _ in t.clips)
                    ],
                )


def correct_roles(engine, state, mix, tracks, song):
    """逐窗判断说话人与歌手的归属，只在证据充分时搬运音频；返回新 tracks、song、编辑区间和歌唱区间。"""
    rate = engine.sample_rate
    cues = spoken_cues(engine, tracks)
    # 先给已知歌唱区间建立参考：至少 0.8 秒、非静音，记录 embedding 与 singing 分数。
    song_refs = []
    for a, b in state.vocal_music_intervals:
        if b - a < 0.8:
            continue
        lo, hi = round(a * rate), round(b * rate)
        v = state.vocals_scaled[lo:hi]
        if np.linalg.norm(v) > 1e-5:
            song_refs.append(
                (
                    lo,
                    hi,
                    _embed_engine_bounded(engine, normalize_level(v), rate),
                    scores(engine, v)["singing"],
                )
            )
    out = list(tracks)
    edits = []
    sung = []
    for lo, hi, in_song, active in _regions(
        state.vocal_music_intervals, tracks, len(mix), rate
    ):
        sl = slice(lo, hi)
        v = state.vocals_scaled[sl]
        x = mix[sl]
        # 静音窗（均方 < 1e-8）没有可判定的内容。
        if np.mean(v * v) < 1e-8:
            continue
        # 只保留在这个窗里能量不低于 vocal stem 16% 的 track。
        active = [
            i
            for i in active
            if np.linalg.norm(tracks[i].audio[sl]) > 0.16 * np.linalg.norm(v)
        ]
        # 已知歌曲区间里还活跃的 track 已超过两个、或 song 与 speech 同时活跃，太乱不处理。
        if len(active) > 2 or (in_song and active):
            continue
        proposals = {}
        pair = separate_roles(
            engine, mix, v, cues, lo, hi, active, song_refs, tracks, proposals
        )
        has_singer = False
        consensus = False
        if pair is not None:
            idx, y, singer, has_singer = pair
        else:
            if len(active) > 1:
                continue
            # 没有成对分离结果时退回到 prompt 提取；在已知歌曲区间还可试共识 turn 和短插话。
            answer = prompted_part(engine, x, v, cues, lo, hi)
            if answer is None and in_song and not active:
                extra = consensus_turn(
                    engine, mix, v, lo, hi, cues, known_song=True, proposals=proposals
                )
                if extra is not None:
                    idx, y, _, _ = extra
                    answer = (idx, y)
                    consensus = True
            if answer is None and in_song and not active:
                short = recover_interjection(
                    engine, mix, state.vocals_scaled, cues, tracks, lo, hi
                )
                if short is not None:
                    idx, part, spans = short
                    out[idx], intervals = transfer_interjection(
                        out[idx], song, part, lo, hi, spans, rate
                    )
                    edits.extend(intervals)
            if answer is None:
                continue
            idx, y = answer
        if active and idx not in active:
            continue
        # 两个说话人同时活跃时，要求成对分离确认了歌手，再把另一人的歌声成分搬进 song。
        if len(active) > 1:
            if pair is None or not has_singer:
                continue
            j = next(j for j in active if j != idx)
            other = out[j].audio[sl]
            if (
                correlation(other, singer) < 0.74
                or correlation(other, singer) - abs(correlation(other, y)) < 0.28
                or correlation(out[idx].audio[sl], y) < 0.64
            ):
                continue
            moved = competing_song(other, y, singer)
            moved = _fade_regions(
                moved, rate, [(0, len(moved) / rate)], fade_ms=engine.config.fade_ms
            )
            audio = out[j].audio.copy()
            audio[sl] -= moved
            out[j] = replace(
                out[j],
                audio=audio,
                origins=tuple(
                    dict.fromkeys(
                        (
                            *out[j].origins,
                            "soundtrack:singer_removed",
                            "soundtrack:paired_roles",
                        )
                    )
                ),
            )
            song[sl] += moved
            sung.append((lo / rate, hi / rate))
            edits.append((lo / rate, hi / rate))
            continue
        spans = voice_activity(engine, y)
        if not spans:
            continue
        new = _fade_regions(y, rate, spans, fade_ms=engine.config.fade_ms)
        repeated = None
        # prompt 估计可能词对但电平不对，于是 song 里会留下一条变小的副本。
        if in_song and pair is None and not consensus:
            # 先做残差投影补电平，再检查是否还有重复词可以回收。
            delta = restore_projection(v, x, new, rate)
            if delta is not None:
                new += delta
            try:
                repeated = remaining_words(engine, x, v, new, cues, idx, lo, hi)
            except (BvrError, RuntimeError, ValueError, OSError):
                pass  # 保留最初那份独立有依据的对话估计，别把整段回退掉。
            if repeated is not None:
                new += repeated
        old = tracks[idx].audio[sl]
        t = out[idx]
        clips = list(t.clips)
        if active:
            # 只有剩余的波形能独立地被认作歌唱而不是另一个词时，才从已有说话人身上搬走。
            left = old - new
            ds = scores(engine, left)
            if np.linalg.norm(left) < 0.15 * np.linalg.norm(old) or (
                not has_singer and ds["singing"] < max(0.18, ds["speech"] + 0.06)
            ):
                continue
            v2, _ = engine._music.separate(x - new, rate)
            if correlation(v2, left) < 0.60:
                continue
            song[sl] += left
            sung.append((lo / rate, hi / rate))
        else:
            # 匿名 track 在已知歌曲区间里，只保留 speech 之外还像本人朗读的爆发段，并从 song 扣除。
            if in_song:
                refs = [
                    t.audio[c.lo : min(c.hi, c.lo + 5 * rate)]
                    for c in cues
                    if c.owner == idx and (c.hi <= lo or c.lo >= hi)
                ]
                spans = keep_reader_bursts(engine, new, spans, refs)
                if not spans:
                    continue
                song[sl] -= new
            clips.extend(((lo / rate + s, lo / rate + e, 0.85) for s, e in spans))
            clips.sort()
        # 新增 clip 置信度统一 0.85，排序后写回；来源标签按触发路径组合。
        signal = t.audio.copy()
        signal[sl] = new
        out[idx] = replace(
            t,
            audio=signal,
            clips=tuple(clips),
            origins=tuple(
                dict.fromkeys(
                    (
                        *t.origins,
                        "soundtrack:role_consensus"
                        if consensus
                        else "voxlock:soundtrack_turn",
                        *(("soundtrack:paired_roles",) if pair is not None else ()),
                        *(
                            ("soundtrack:verified_repeat",)
                            if repeated is not None
                            else ()
                        ),
                    )
                )
            ),
        )
        edits.append((lo / rate, hi / rate))
    return out, song, edits, sung
