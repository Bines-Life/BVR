"""只有当孤儿 clip 的波形跟着歌手走时，才把它还给 singing 喵。"""

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .audio_ops import _embed_engine_bounded
from .boundary_identity import matches_boundary
from .soundtrack_cues import spoken_cues
from .sung_evidence import correlation, scores


def _sung_tails(engine, state, tracks, song):
    """找出其实是歌声尾巴的孤儿 track，返回 `{track 下标: (start, end)}`。"""
    r = engine.sample_rate
    # 只在 turn_grouping 路线、至少两条 track、且歌唱置信度 >= 0.7 时才考虑。
    if (
        len(tracks) < 2
        or state.route != "turn_grouping"
        or state.vocal_music_confidence < 0.7
    ):
        return {}
    result = {}
    cues = None
    for i, t in enumerate(tracks):
        # 只挑匿名、单 clip 的 turn。
        if t.speaker_id or len(t.clips) != 1:
            continue
        a, b, _ = t.clips[0]
        sl = slice(round(a * r), round(b * r))
        part = t.audio[sl]
        # 时长 0.12~0.45 秒，且整条 track 的音频几乎都集中在 clip 里（无额外残留）。
        if not 0.12 <= b - a <= 0.45 or np.linalg.norm(part) < 0.999 * np.linalg.norm(
            t.audio
        ):
            continue
        # 前面 0.35 秒内要紧接着一段 >= 2.5 秒的歌唱区间，而且 clip 不能和别的 turn 重叠。
        before = [
            (s, h)
            for s, h in state.vocal_music_intervals
            if h - s >= 2.5 and 0 <= a - h <= 0.35
        ]
        if not before or any(
            max(a, s) < min(b, h)
            for j, ot in enumerate(tracks)
            if j != i
            for s, h, _ in ot.clips
        ):
            continue
        # 波形得跟 vocal stem 高度相关（>= 0.78），语音分不能高（<= 0.55），VAD 也切不出段。
        if (
            correlation(part, state.vocals_scaled[sl]) < 0.78
            or scores(engine, part)["speech"] > 0.55
        ):
            continue
        if engine._segmenter.segments(normalize_level(np.pad(part, r // 3)), r):
            continue
        # 在最近那段歌唱的尾部取 1.70~0.08 秒前的干净片段当歌手参考。
        left, right = max(before, key=lambda sh: sh[1])
        start, stop = right - 1.70, right - 0.08
        if any(max(start, s) < min(stop, h) for ot in tracks for s, h, _ in ot.clips):
            continue
        ref = song[round(start * r) : round(stop * r)]
        if cues is None:
            cues = spoken_cues(engine, tracks)
        # 其他每位说话人都要有一段 >= 0.80 秒的干净 cue，作为反例基准。
        clean = [
            c
            for c in cues
            if c.owner != i
            and c.hi <= round(left * r)
            and tracks[c.owner].audio[c.lo : c.hi].size >= 0.80 * r
        ]
        if not clean or {q.owner for q in clean} != set(range(len(tracks))) - {i}:
            continue
        # 最长的干净 turn 是稳定反例：其他已确立说话人不能已经和这个孤儿匹配上。
        c = max(clean, key=lambda c: c.hi - c.lo)
        v = _embed_engine_bounded(engine, normalize_level(part), r)
        if any(
            v @ q.vector >= engine.config.music_first_speaker_similarity for q in clean
        ):
            continue
        if matches_boundary(
            engine,
            part,
            ref,
            tracks[c.owner].audio[c.lo : min(c.hi, c.lo + 5 * r)],
        ):
            result[i] = (a, b)
    return result


def return_sung_tails(engine, state, tracks, song):
    """把已导出的尾巴搬回 song，同时保留所有已确立的对话 track；返回保留下标与搬动区间。"""
    try:
        moves = _sung_tails(engine, state, tracks, song)
    except (BvrError, RuntimeError, ValueError, OSError):
        moves = {}
    # 全部 track 都被判成尾巴太可疑，宁可一个都不搬。
    if len(moves) == len(tracks):
        moves = {}
    r = engine.sample_rate
    # 就地把尾巴加进 song，之后保留的下标就是没被搬走的那批。
    for i, (a, b) in moves.items():
        sl = slice(round(a * r), round(b * r))
        song[sl] += tracks[i].audio[sl]
    return [i for i in range(len(tracks)) if i not in moves], list(moves.values())
