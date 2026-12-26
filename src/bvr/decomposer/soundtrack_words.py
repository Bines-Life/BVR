"""不需要词位置或数量提示，直接找出歌唱底下回归说话人的短词喵。"""

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded, _fade_regions
from .soundtrack_cues import anchored_cues, spoken_cues
from .soundtrack_gaps import diarized_segments, overlap
from .soundtrack_interjection import _bursts
from .soundtrack_word_identity import returns_to_speaker
from .soundtrack_word_wave import local_word

# 标明这段音频是从歌唱里找回的回归短词。
ORIGIN = "soundtrack:returned_word"


def _returns(groups, cues, left, right, rate):
    """在各套 diarization 视图里找窗口内与其他说话人重叠的短事件，并匹配已知 cue 后 yield。"""
    for group in groups:
        for q in group:
            a, b = q.start, q.end
            # 事件须落在检索窗口（前后各留 0.08 秒）内，时长 0.16~1.2 秒。
            if not (left - 0.08 <= a < b <= right + 0.08 and 0.16 <= b - a <= 1.2):
                continue
            if not any(
                z.speaker != q.speaker
                and overlap(left, right, z.start, z.end) > 0.12
                and overlap(a - 0.5, b + 0.5, z.start, z.end) > 0.15
                for z in group
            ):
                continue
            # 聚类编号只在各自整文件视图内有意义；要分别关联到窗口外不重叠的 voiced cue，绝不按编号对应。
            disjoint = [
                c
                for c in cues
                if c.hi <= round(left * rate) or c.lo >= round(right * rate)
            ]
            known = anchored_cues(group, q.speaker, disjoint, rate)
            if known:
                yield a, b, known


def _compact_parts(engine, song, start, stop):
    """把 `[start, stop]` 的 song 用 pair 分离器拆成两路，挑出相对孤立且够响的 burst yield 出来。"""
    rate = engine.sample_rate
    clip = song[round(start * rate) : round(stop * rate)]
    pair = engine._pair_separator.separate(clip)
    if pair is None or len(pair) != 2:
        return
    for i, lane in enumerate(pair):
        size = np.linalg.norm(lane)
        # 整路能量不足 clip 的 5.5% 就认为没东西。
        if size < 0.055 * np.linalg.norm(clip):
            continue
        for a, b in _bursts(lane, clip, rate):
            # 歌手也会有短音节；这路必须能解释一个孤立事件，而不是整个窗口里持续不断的旋律。
            span = slice(
                max(0, round((a - 0.16) * rate)),
                min(len(lane), round((b + 0.16) * rate)),
            )
            if np.linalg.norm(lane[span]) >= 0.86 * size and np.linalg.norm(
                lane[span]
            ) > 0.14 * np.linalg.norm(clip[span]):
                yield start + a - 0.04, start + b + 0.04, lane, pair[1 - i]


def _word(engine, start, end, lo, hi, window, mixture, lane, rival, tracks, known):
    """估计 `[start, end]` 处的短词并核对身份，返回 `(说话人下标, 波形)` 或 `None`。"""
    r = engine.sample_rate
    s, h = round(start * r), round(end * r)
    # 在核心区间前后各扩 0.30 秒，但不越出 `[lo, hi]` 的环境窗。
    a, b = max(lo, s - round(0.30 * r)), min(hi, h + round(0.30 * r))
    local = slice(a - lo, b - lo)
    core = slice(s - a, h - a)
    # `local_word` 返回两份估计：`token` 用于身份，`wave` 用于实际叠加。
    result = local_word(
        engine, window[local], mixture[a:b], lane[local], rival[local], core
    )
    if result is None:
        return None
    token, wave = result
    vec = lambda z: _embed_engine_bounded(engine, normalize_level(z), r)
    identity, other = vec(token), vec(rival[s - lo : h - lo])
    # 用窗口里词前后较长的一侧（最多 2 秒）当歌手参考。
    before = window[: max(0, s - lo - round(0.1 * r))]
    after = window[min(len(window), h - lo + round(0.1 * r)) :]
    singer = max((before, after), key=len)[: 2 * r]
    confirmed = set()
    for c in known:
        # 先看 embedding：要像本人、比对手更像一个 margin；再用检索测试复核。
        score = float(c.vector @ identity)
        if (
            score < 0.20
            or score - float(c.vector @ other)
            < engine.config.extraction_consistency_margin
        ):
            continue
        if returns_to_speaker(
            engine, token, tracks[c.owner].audio[c.lo : min(c.hi, c.lo + 5 * r)], singer
        ):
            confirmed.add(c.owner)
    # 必须唯一指向一个说话人；两个都像就说明分不清，丢掉。
    return (confirmed.pop(), wave) if len(confirmed) == 1 else None


def recover_returning_words(engine, state, mix, tracks, song):
    """在歌唱区间里搜回归短词并搬回 speech，返回更新后的 tracks、song 以及已搬区间。"""
    # 至少要有一条 >= 0.8 秒的 clip，且四个关键模型都不能缺席。
    if not any(h - s >= 0.8 for t in tracks for s, h, _ in t.clips) or any(
        m is None
        for m in (
            engine._pair_separator,
            engine._wideband,
            engine._diarizer,
            engine._extractor,
        )
    ):
        return tracks, song, []
    rate = engine.sample_rate
    # `groups` 与 `cues` 都是懒加载，只有真遇到候选片段才计算。
    groups = cues = None
    out = list(tracks)
    moved = []
    for left, right in state.vocal_music_intervals:
        if right - left < 1.6:
            continue
        # 将长歌唱区间切成至多 8 秒、彼此间隔约 6.5 秒的搜索窗。
        for a in np.linspace(
            left,
            max(left, right - 8),
            max(1, int(np.ceil((right - left - 8) / 6.5)) + 1),
        ):
            b = min(a + 8, right)
            # 窗口和已有 clip 有任何重叠都跳过，避免重复认领。
            if any(overlap(a, b, s, h) > 0 for t in out for s, h, _ in t.clips):
                continue
            lo, hi = round(a * rate), round(b * rate)
            for s, h, lane, rival in _compact_parts(engine, song, a, b):
                if cues is None:
                    cues = spoken_cues(engine, tracks)
                if not cues:
                    return out, song, moved
                if groups is None:
                    groups = [
                        diarized_segments(engine, signal)
                        for signal in (mix, state.vocals_scaled)
                    ]
                matches = [
                    (l, u, cs)
                    for l, u, cs in _returns(groups, cues, a, b, rate)
                    if overlap(s, h, l, u) >= 0.10
                ]
                # 同一个 burst 出现两种互相矛盾的归属就算含糊，跟先处理哪套视图无关。
                if len({c.owner for _, _, cs in matches for c in cs}) != 1:
                    continue
                for l, u, known in matches:
                    # 词的时间范围在 burst、窗口、事件三者交集上各扩 0.18 秒。
                    start, end = max(s, a, l - 0.18), min(h, b, u + 0.18)
                    if any(overlap(start, end, v, w) > 0 for v, w in moved):
                        continue
                    answer = _word(
                        engine,
                        start,
                        end,
                        lo,
                        hi,
                        song[lo:hi],
                        mix,
                        lane,
                        rival,
                        out,
                        known,
                    )
                    if answer is None:
                        continue
                    i, wave = answer
                    sl = slice(round(start * rate), round(end * rate))
                    # 叠加前整段做淡入淡出；speech 加、song 减，两边等量搬运。
                    wave = _fade_regions(
                        wave,
                        rate,
                        [(0, len(wave) / rate)],
                        fade_ms=engine.config.fade_ms,
                    )
                    # 新 clip 置信度统一 0.85；一个 burst 只认一个归属，处理完就跳出当前 match 循环。
                    track = out[i]
                    audio = track.audio.copy()
                    audio[sl] += wave
                    if not moved:
                        song = song.copy()
                    song[sl] -= wave
                    out[i] = replace(
                        track,
                        audio=audio,
                        clips=tuple(sorted((*track.clips, (start, end, 0.85)))),
                        origins=tuple(dict.fromkeys((*track.origins, ORIGIN))),
                    )
                    moved.append((float(start), float(end)))
                    break
    return out, song, moved
