"""找回被后续重叠分离整个漏掉的已分类对白喵。靠 diarizer 证据认领归属，才不是随便塞回去呢。"""

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded, _fade_regions
from .context import _DecomposerContext
from .sung_evidence import scores
from .types import _MusicFirstState, _SpeechCandidate


def overlap(a, b, s, e):
    """返回区间 `[a, b)` 与 `[s, e)` 的重叠时长，不重叠时返回 0.0喵。"""
    return max(0.0, min(b, e) - max(a, s))


def diarized_segments(engine, source):
    """对 `source` 跑一遍 diarizer，优先返回原始 segment，没有时退回普通结果喵。"""
    diarized = engine._diarizer.process(normalize_level(source), engine.sample_rate)
    return diarized.raw_segments or diarized.segments


def recover_background_turns(
    engine: _DecomposerContext,
    state: _MusicFirstState,
    tracks: list[_SpeechCandidate],
    mix: np.ndarray,
):
    """在语音区间里找空洞并按 diarizer 投票把对白补回对应轨道，返回 `(轨道, 区间, 缓存)`喵。"""
    r = engine.sample_rate
    if engine._diarizer is None:
        return tracks, [], ((), ())
    holes = []
    for s, e in state.speech_intervals:
        # 候选空洞：时长 0.55~9 秒、没被任何 clip 覆盖、也不属于人声+音乐或未分类区间喵。
        if (
            not 0.55 <= e - s <= 9
            or any(overlap(s, e, a, b) for t in tracks for a, b, _ in t.clips)
            or any(
                overlap(s, e, a, b)
                for a, b in (
                    *state.vocal_music_intervals,
                    *state.unclassified_intervals,
                )
            )
        ):
            continue
        sl = slice(round(s * r), round(e * r))
        x = state.vocals_scaled[sl]
        sem = scores(engine, x)
        # 语义上必须明确是说话而不是歌/音乐，VAD 也必须在两端留白之后仍然检出语音喵。
        if (
            sem["speech"] < 0.80
            or max(sem["music"], sem["singing"]) > 0.30
            or not engine._segmenter.segments(
                normalize_level(np.pad(x, (r // 4, r // 4))), r
            )
        ):
            continue
        holes.append((s, e))
    if not holes:
        return tracks, [], ((), ())

    # dry 是纯人声上的 diarization，original 是原始混合上的，两者后面都要用到喵。
    dry = diarized_segments(engine, state.vocals_scaled)
    original = diarized_segments(engine, mix)
    out = list(tracks)
    spans = []
    anchors = []
    for i, t in enumerate(tracks):
        for a, b, _ in t.clips:
            # 锚点 clip 要够长 0.48 秒，且与其他轨道的 clip 重叠不能超过 0.13 秒（避免重叠说话）。
            if b - a < 0.48 or any(
                overlap(a, b, aa, bb) > 0.13
                for j, ot in enumerate(tracks)
                if i != j
                for aa, bb, _ in ot.clips
            ):
                continue
            z = t.audio[round(a * r) : round(b * r)]
            anchors.append(
                (i, a, b, _embed_engine_bounded(engine, normalize_level(z), r))
            )
    for s, e in holes:
        # 按每个说话人在空洞内的覆盖时长投票，选票数最高的那个。
        votes = {
            k: sum(overlap(s, e, q.start, q.end) for q in dry if q.speaker == k)
            for k in {q.speaker for q in dry}
        }
        keys = sorted(votes, key=lambda k: votes[k], reverse=True)
        # 赢家要覆盖至少 60%，第二名不能超过 15%，否则归属有争议就放弃喵。
        if (
            not keys
            or votes[keys[0]] < 0.60 * (e - s)
            or (len(keys) > 1 and votes[keys[1]] > 0.15 * (e - s))
        ):
            continue
        # 原始混合上的 diarization 也得在空洞里覆盖至少 55%，否则只是纯人声图上的幻觉。
        if max((overlap(s, e, q.start, q.end) for q in original), default=0) < 0.55 * (
            e - s
        ):
            continue
        sl = slice(round(s * r), round(e * r))
        z = state.vocals_scaled[sl]
        vec = _embed_engine_bounded(engine, normalize_level(z), r)
        owner_time = np.zeros(len(tracks))
        by_voice = np.full(len(tracks), -1.0)
        for i, a, b, other in anchors:
            owner_time[i] += sum(
                overlap(a, b, q.start, q.end) for q in dry if q.speaker == keys[0]
            )
            by_voice[i] = max(by_voice[i], float(vec @ other))
        idx = int(np.argmax(owner_time))
        oth = np.arange(len(tracks)) != idx
        # 赢家轨道要有 0.60 秒以上的同类锚点、其他轨道不能追得太近，且 embedding 要匹配喵。
        if (
            owner_time[idx] < 0.60
            or np.any(owner_time[oth] > 0.25 * owner_time[idx])
            or by_voice[idx] < engine.config.music_first_speaker_similarity - 0.12
            or np.any(
                by_voice[oth] + engine.config.extraction_consistency_margin
                >= by_voice[idx]
            )
        ):
            continue
        old = out[idx]
        audio = old.audio.copy()
        # 用纯人声图上的对应片段替换空洞位置，并加淡入淡出喵。
        audio[sl] = _fade_regions(
            z, r, [(0, len(z) / r)], fade_ms=engine.config.fade_ms
        )
        out[idx] = replace(
            old,
            audio=audio,
            clips=tuple(
                sorted((*old.clips, (s, e, min(1.0, float(votes[keys[0]] / (e - s))))))
            ),
            origins=tuple(
                dict.fromkeys((*old.origins, "diarization:recovered_background_turn"))
            ),
        )
        spans.append((s, e))
    return out, spans, (dry, original)
