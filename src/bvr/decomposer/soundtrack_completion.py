"""把已确认对白回合里缺失的片段从加性背景中挪回来喵。挪之前要过嵌入、音色、双向归属好几道检查。"""

from dataclasses import replace
from itertools import pairwise

import numpy as np

from ..audio import normalize_level
from ..timeline import merge_intervals
from .audio_ops import (
    _embed_engine_bounded,
    _fade_regions,
    _frame_activity_intervals,
)
from .short_turn_identity import owned_fragments, reciprocal_owner
from .soundtrack_cues import spoken_cues
from .soundtrack_gaps import diarized_segments, overlap
from .turn_completion_filter import compatible_vocal_image, owned_wave
from .turn_completion_views import agreed_part, local_views
from .voiced_residual import sustained_voice

# 写入候选来源的标签，表示该片段是从背景补完回来的对白喵。
ORIGIN = "soundtrack:completed_dialogue"


def _activity(z, rate):
    """对一段音频做 40ms 帧、20ms hop 的活跃区间检测，返回合并后的区间列表喵。"""
    return _frame_activity_intervals(
        z,
        rate,
        frame_ms=40,
        hop_ms=20,
        relative_floor_db=24,
        absolute_floor_dbfs=-54,
        min_duration_seconds=0.08,
        merge_gap_seconds=0.04,
    )


def _gaps(tracks, confirmed, regions, blocked, duration):
    """逐个 diarization 区段查找可供补完的空洞，逐条 yield `(轨道下标, 起, 止, anchors, spans)`喵。"""
    for q in regions:
        a, b = max(0, q.start), min(duration, q.end)
        # 被屏蔽的区段和超过 6 秒的长区段都不处理；旁边若有别的说话人压着也不行。
        if any(overlap(a, b, s, h) for s, h in blocked):
            continue
        if not 1 <= b - a <= 6 or any(
            z.speaker != q.speaker and overlap(a, b, z.start, z.end) > 0.05
            for z in regions
        ):
            continue
        for i, t in enumerate(tracks):
            anchors = merge_intervals(
                [
                    (max(a, s, x), min(b, h, y))
                    for s, h, _ in t.clips
                    for x, y in confirmed
                    if min(b, h, y) - max(a, s, x) > 0.15
                ]
            )
            # 锚点至少两段，且每段长度落在 0.18~0.90 秒之间，太短或太长都不足以定位音色喵。
            if len(anchors) < 2 or any(
                h - s < 0.18 or h - s > 0.90 for s, h in anchors
            ):
                continue
            # 先验轨道本身已经拥有这些 anchors。其他轨道若有占用中的 clip，或存在可信的
            # 演唱区段，就说明这里不是无人认领的延续，直接排除喵。
            if any(
                overlap(a, b, s, h) > 0
                for j, v in enumerate(tracks)
                if j != i
                for s, h, _ in v.clips
            ):
                continue
            # 在相邻锚点之间找出仍空白、长度 0.16~0.65 秒的候选小段。
            spans = [
                (start, end)
                for (_, start), (end, _) in pairwise([(a, a), *anchors, (b, b)])
                if 0.16 <= end - start <= 0.65
                and not any(overlap(start, end, s, h) > 0.001 for s, h, _ in t.clips)
            ]
            if spans:
                yield i, a, b, anchors, spans


def _rivals(engine, tracks, cues, part, owner, lo, hi):
    """为这段待补音频挑出最多两个最像、但属于其他说话人的竞争参考波形喵。"""
    rate = engine.sample_rate
    vec = _embed_engine_bounded(engine, normalize_level(part), rate)
    ranked = sorted(
        (c for c in cues if c.owner != owner and (c.hi <= lo or c.lo >= hi)),
        key=lambda c: float(vec @ c.vector),
        reverse=True,
    )
    foils = {}
    # 每个竞争说话人只取相似度最高的那条 cue，最多取前两秒音频作波形参考。
    for c in ranked:
        foils.setdefault(
            c.owner, tracks[c.owner].audio[c.lo : min(c.hi, c.lo + 3 * rate)]
        )
    return list(foils.values())[:2]


def complete_owned_turn(
    engine, mix, tracks, background, confirmed, segments, blocked=()
):
    """尝试把已确认回合的缺失片段从背景搬到所属轨道，返回 `(轨道列表, 背景, 改动区间)`喵。"""
    r = engine.sample_rate
    # 没有已确认片段、少说话人轨或没启用 diarizer 时直接原样返回。
    if not confirmed or len(tracks) < 2 or engine._diarizer is None:
        return tracks, background, []
    regions = segments or diarized_segments(engine, mix)
    cues = None
    out = list(tracks)
    moves = []
    for i, a, b, anchors, spans in _gaps(
        tracks, confirmed, regions, blocked, len(mix) / r
    ):
        t = tracks[i]
        views = local_views(engine, mix, background, t, anchors, a, b)
        if not views:
            continue
        # 用锚点处原有轨道音频作为该说话人的归属参考。
        own = [t.audio[round(s * r) : round(h * r)] for s, h in anchors]
        for start, end in spans:
            l, h = round(start * r), round(end * r)
            # 已经挪过或目标位置本来就有非零采样，跳过，保证一个采样只搬一次喵。
            if any(overlap(start, end, s, e) for s, e in moves) or np.any(t.audio[l:h]):
                continue
            delta = agreed_part(views, l, h, background[l:h])
            if delta is None:
                continue
            active = _activity(delta, r)
            if not active:
                continue
            part = _fade_regions(delta, r, active, fade_ms=engine.config.fade_ms)
            lo, hi = views[0][:2]
            # 要求补出来的片段与原混合里的局部人声图像兼容，防止凭空造声喵。
            if not compatible_vocal_image(engine, mix[lo:hi], l - lo, part):
                continue
            # cues 计算成本不低，真正走到这一步才懒加载。
            if cues is None:
                cues = spoken_cues(engine, tracks)
            choices = _rivals(engine, tracks, cues, part, i, l, h)
            if not choices:
                continue
            if not reciprocal_owner(engine, part, own, choices):
                continue
            filtered = owned_wave(engine, part, own, choices)
            if filtered is None:
                continue
            # 整段归属通过还不够，再逐小片验证，只保留真正属于该说话人的碎片喵。
            part = np.zeros_like(filtered)
            active = []
            for first, last in owned_fragments(engine, filtered, own, choices):
                z = filtered[first:last]
                z = _fade_regions(z, r, _activity(z, r), fade_ms=engine.config.fade_ms)
                voiced = sustained_voice(z, r)
                intervals = _activity(voiced, r)
                part[first:last] = _fade_regions(
                    voiced, r, intervals, fade_ms=engine.config.fade_ms
                )
                active.extend((first / r + s, first / r + e) for s, e in intervals)
            if not active:
                continue
            # 第一次真正要改背景时才复制一份，之前都共享原数组，省得白拷贝喵。
            if not moves:
                background = background.copy()
            audio = out[i].audio.copy() if out[i] is t else out[i].audio
            # 加性搬运：目标轨加上，背景同步减去，保证总和不漂移。
            audio[l:h] += part
            background[l:h] -= part
            added = [(start + s, start + e) for s, e in active]
            out[i] = replace(
                out[i],
                audio=audio,
                clips=tuple(
                    sorted((*out[i].clips, *[(s, e, t.confidence) for s, e in added]))
                ),
                origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
            )
            moves.extend(added)
    return out, background, merge_intervals(moves)
