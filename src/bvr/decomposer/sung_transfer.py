"""把已被证实的唱歌片段从匿名语音轨挪出去，同时不丢任何采样喵。

挪走的是轨道里原有的波形，背景端只做叠加，不改动别人的轨。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .music_overlap import _blocks
from .stereo_validation import _simultaneous
from .sung_evidence import correlation, scores, sung_confidence
from .types import _SpeechCandidate


def _transferred(
    track: _SpeechCandidate, spans: list[tuple[float, float]], rate: int, fade_ms: float
):
    """从轨道里把 `spans` 区间静音并切掉，返回改过的轨道、被挪走的波形和实际区间喵。

    切点处加短淡出，避免留下咔哒声；剩余的片段仍保留原 clip 的置信度。
    """
    kept = track.audio.copy()
    clips = []
    moved = []
    for s, e, confidence in track.clips:
        head = s
        for a, b in spans:
            left, right = max(s, a), min(e, b)
            # 这一小段不与待挪区间相交，继续往后找。
            if right <= left:
                continue
            # 区间前面的部分原样留在 track 上。
            if head < left:
                clips.append((head, left, confidence))
            lo, hi = round(left * rate), round(right * rate)
            # 淡出长度不超过区间长度的一半，免得短片段被淡没了。
            fade = min(round(fade_ms * rate / 1000), (hi - lo) // 2)
            gain = np.zeros(hi - lo, dtype=np.float32)
            # 区间左侧还在 clip 内部时做淡出，淡出的那一小截也算进 clip。
            if fade:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if left > s:
                    gain[:fade] = 1 - ramp
                    clips.append((left, left + fade / rate, confidence))
                if right < e:
                    gain[-fade:] = ramp
                    clips.append((right - fade / rate, right, confidence))
            kept[lo:hi] *= gain
            moved.append((left, right))
            head = right
        if head < e:
            clips.append((head, e, confidence))
    return (
        replace(track, audio=kept, clips=tuple(sorted(clips))),
        track.audio - kept,
        moved,
    )


def transfer_sung_tracks(
    engine: _DecomposerContext, tracks: list[_SpeechCandidate], residual: np.ndarray
) -> list[_SpeechCandidate]:
    """找到匿名语音轨里确属唱歌的区块并挪到背景的演唱总线，返回更新后的轨道列表喵。

    没有符合条件的区块、或缺少必要模型时，原样返回 `tracks` 不做任何改动。
    """
    state = engine._music_first_state
    rate = engine.sample_rate
    # 仅支持 music-first 常规路由 + 未知人数 + 匿名轨 + 两侧语义/音乐模型都在的场景。
    if (
        state is None
        or state.route.startswith("stereo_dialogue_over_")
        or len(tracks) < 2
        or engine.config.num_speakers != -1
        or engine.config.continuous_sepformer_stems
        or engine._semantic is None
        or engine._music is None
    ):
        return tracks
    accepted: dict[int, list[tuple[float, float]]] = {}
    conf = []
    for lo, hi, _, _ in _blocks(tracks, state, len(residual), rate):
        # 每个核心区块本身都要过校验；只在相邻上下文里唱，不能当作挪走这条轨里
        # 某个说话片段的理由。
        seg = slice(lo, hi)
        active = [
            (i, t.audio[seg])
            for i, t in enumerate(tracks)
            if any(e * rate > lo and s * rate < hi for s, e, _ in t.clips)
        ]
        if len(active) < 2:
            continue
        for i, c in active:
            if tracks[i].speaker_id:
                continue
            try:
                score = sung_confidence(engine, c)
                if not score:
                    continue
                # 至少要有另一个同时发声、明确是语音、且与这段唱歌不像的说话人，
                # 才说明这里确实是「人在唱」而不是普通对话。
                if not any(
                    _simultaneous(c, x, rate)
                    and scores(engine, x)["speech"] >= 0.7
                    and abs(correlation(c, x)) < 0.3
                    for j, x in active
                    if i != j
                ):
                    continue
                # 先把其他已归属的说话人从混音里拿掉，再让独立的音乐模型
                # 从这个混合里把同一段唱歌波形找回来。
                target = residual[seg] + c
                v, bed = engine._music.separate(target, rate)
                if (
                    len(v) != len(c)
                    or len(bed) != len(c)
                    or correlation(v, c) < 0.68
                    or abs(correlation(bed, c)) > 0.35
                ):
                    continue
                if scores(engine, bed)["music"] < 0.45 or not sung_confidence(
                    engine, v
                ):
                    continue
            except (BvrError, RuntimeError, OSError, ValueError):
                continue
            accepted.setdefault(i, []).append((lo / rate, hi / rate))
            conf.append(score)
    if not accepted:
        return tracks
    # 这是对已有音频的搬移。背景本来就是把这段减掉才成形的，
    # 所以背景和其它没被点名的说话人一律保持原样。
    song = _fade_regions(
        state.vocals_scaled,
        rate,
        state.vocal_music_intervals,
        fade_ms=engine.config.fade_ms,
    )
    output = []
    spans = []
    for i, t in enumerate(tracks):
        if i not in accepted:
            output.append(t)
            continue
        kept, moved, parts = _transferred(
            t, merge_intervals(accepted[i]), rate, engine.config.fade_ms
        )
        # 挪完之后 track 还留着波形却没有 clip 的情况下，宁可放弃这次搬移，
        # 别造出一条「有声音但不该出现」的轨。
        if not parts or (not kept.clips and np.any(kept.audio)):
            output.append(t)
            continue
        song += moved
        spans += parts
        if kept.clips:
            output.append(kept)
    if not spans:
        return tracks
    # 把搬移结果写回 music-first 状态，置信度取新证据与原值的较大者。
    engine._music_first_state = replace(
        state,
        singing_rendered=song,
        transferred_singing_intervals=tuple(merge_intervals(spans)),
        vocal_music_intervals=tuple(
            merge_intervals([*state.vocal_music_intervals, *spans])
        ),
        vocal_music_confidence=max(state.vocal_music_confidence, float(np.mean(conf))),
    )
    return output
