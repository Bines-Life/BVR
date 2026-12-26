"""只有当两种人声视图看法一致时，才把残差里的词还给已确立的 turn 喵。"""

from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded, _fade_regions
from .music_first_activity import _fit_music_stems
from .soundtrack_cues import voice_activity
from .soundtrack_gaps import overlap
from .soundtrack_reference_check import confirms_neighbor
from .sung_evidence import correlation, scores


def _common_wave(remaining, independent):
    """按 `independent` 对 `remaining` 的投影做 STFT 软掩码，返回共同波形成分。"""
    # 512 点窗、384 点重叠，hop 为 128，和整条流程的 STFT 网格对齐。
    spectrum = lambda z: stft(z, nperseg=512, noverlap=384)[2]
    a, b = map(spectrum, (remaining, independent))
    # 分母加 1e-12 防静音 bin 除零；掩码截在 [0, 1]，不产生负增益。
    mask = np.clip((b * a.conj()).real / (abs(a) ** 2 + 1e-12), 0, 1)
    return istft(a * mask, nperseg=512, noverlap=384)[1][: len(remaining)].astype(
        "float32"
    )


def _dominant(segs, a, b):
    """统计区间 `[a, b]` 内各说话人的重叠票数，返回唯一领先者；不占优就返回 `None`。"""
    votes = {}
    for q in segs:
        votes[q.speaker] = votes.get(q.speaker, 0.0) + overlap(a, b, q.start, q.end)
    order = sorted(votes, key=votes.get, reverse=True)
    # 领先者至少覆盖 0.35 秒且不低于区间长度的 52%，第二名也不能超过 12%，否则算含糊。
    if (
        not order
        or votes[order[0]] < min(0.35, 0.52 * (b - a))
        or (len(order) > 1 and votes[order[1]] > 0.12 * (b - a))
    ):
        return None
    return order[0]


def _clips(prior, extra):
    """把新增区间 `extra` 合进已有 clip 列表，已有区间保留原置信度。"""
    # 保留已有置信度，只把之前没覆盖到的采样点按 0.85 补进去喵。
    spans = list(prior)
    for a, b in extra:
        # 逐段挖掉已有 clip 覆盖的部分，剩下的才是待补的新片段。
        pending = [(a, b)]
        for l, h, _ in prior:
            pending = [
                (s, e)
                for u, v in pending
                for s, e in [(u, min(l, v)), (max(h, u), v)]
                if e > s
            ]
        spans.extend((s, e, 0.85) for s, e in pending)
    return tuple(sorted(spans))


def complete_partial_turns(engine, state, mix, tracks, diar, song):
    """在已确立的 turn 附近补回被漏掉的残差词，返回更新后的 tracks 和新增区间列表。"""
    r = engine.sample_rate
    # `dry` 与 `original` 是两套 diarization 视图，只有两边都认可才会动手。
    dry, original = diar
    if not dry or engine._music is None:
        return tracks, []
    total = sum((t.audio for t in tracks), start=np.zeros_like(mix))
    # `left` 是当前还没归属的人声残差，`bg` 是扣掉人声和 song 后的纯背景。
    left = state.vocals_scaled - song - total
    bg = mix - song - total
    fitted = _fit_music_stems(bg, *engine._music.separate(bg, r))
    if fitted is None:
        return tracks, []
    repeat = fitted[0]
    out = list(tracks)
    edits = []
    slc = lambda a, b: slice(round(a * r), round(b * r))
    emb = lambda z: _embed_engine_bounded(engine, normalize_level(z), r)
    anchors = []
    # 先收集高置信度的已归属片段做 anchor：时长、相关性和能量占比都得过线。
    for i, t in enumerate(tracks):
        for a, b, _ in t.clips:
            sl = slc(a, b)
            y = t.audio[sl]
            v = state.vocals_scaled[sl]
            # 太短、和 vocal stem 不像、或能量过低的切片不配当 anchor。
            if (
                b - a < 0.40
                or correlation(y, v) < 0.78
                or np.linalg.norm(y) < 0.52 * np.linalg.norm(v)
            ):
                continue
            k = _dominant(dry, a, b)
            j = _dominant(original, a, b)
            if k is not None and j is not None:
                anchors.append((i, a, b, k, j, emb(y)))
    # 再扫 `dry` 里的每段 diarization，跳过长度异常、已被编辑、落在音乐/未分类区间的段。
    for q in dry:
        a, b = q.start, min(q.end, len(mix) / r)
        sl = slc(a, b)
        if not 0.50 <= b - a <= 8 or _dominant(dry, a, b) != q.speaker:
            continue
        if any(overlap(a, b, s, e) > 0 for s, e in edits):
            continue
        if any(
            overlap(a, b, s, e) > 0
            for s, e in (*state.vocal_music_intervals, *state.unclassified_intervals)
        ):
            continue
        if sum(overlap(a, b, s, e) for s, e in state.speech_intervals) < 0.8 * (b - a):
            continue
        # 原始视图里这段必须归到同一位说话人，且覆盖不少于 72%。
        j = _dominant(original, a, b)
        if j is None or sum(
            overlap(a, b, s.start, s.end) for s in original if s.speaker == j
        ) < 0.72 * (b - a):
            continue
        # 对齐到整条程序的 STFT 网格（512 窗 / 128 hop），但只分配一个短 turn。
        first = max(0, (sl.start - 512) // 128 * 128)
        last = min(len(left), (sl.stop + 512 + 127) // 128 * 128)
        z = _common_wave(left[first:last], repeat[first:last])[
            sl.start - first : sl.stop - first
        ]
        v = state.vocals_scaled[sl]
        if (
            np.linalg.norm(z) < 0.24 * np.linalg.norm(v)
            or correlation(repeat[sl], left[sl]) < 0.78
        ):
            continue
        sem = scores(engine, z)
        # 语义分数要求：像语音，且音乐/歌唱成分都很低。
        if sem["speech"] < 0.85 or max(sem["music"], sem["singing"]) > 0.32:
            continue
        vz, vr = emb(z), emb(repeat[sl])
        # 两行投票分别来自残差词 z 和重复段 repeat：列是 track，-1.0 表示没有 anchor 支持。
        votes = np.full((2, len(tracks)), -1.0)
        examples = {}
        local = set()
        for i, s, e, k, m, w in anchors:
            if max(s - b, a - e, 0) < 1.2 and (k, m) == (q.speaker, j):
                local.add(i)
            if (e <= a or s >= b) and (i not in examples or vz @ w > examples[i][0]):
                examples[i] = (vz @ w, tracks[i].audio[slc(s, e)])
            votes[:, i] = np.maximum(votes[:, i], (vz @ w, vr @ w))
        leaders = votes.argmax(axis=1)
        i = int(leaders[0])
        # 两票必须投给同一条 track，且它还得是附近的 local anchor，最低票数 0.30。
        oth = np.arange(len(tracks)) != i
        if i not in local or leaders[1] != i or np.min(votes[:, i]) < 0.30:
            continue
        # 找出票数与领先者相差不到 margin 的竞争者。
        close = np.flatnonzero(
            oth
            & np.any(
                votes + engine.config.extraction_consistency_margin > votes[:, i, None],
                axis=0,
            )
        )
        used_remix = False
        # 只有一个紧追的竞争者时才允许用双人 remix 复核，而且两个例子都得齐。
        if len(close):
            if len(close) != 1 or i not in examples or close[0] not in examples:
                continue
            used_remix = confirms_neighbor(
                engine, z, examples[i][1], examples[close[0]][1]
            )
            if not used_remix:
                continue
        voiced = voice_activity(engine, z)
        if not voiced:
            continue
        # 只把有语音活动的部分淡入后叠加到对应 track，并补上 clip 与来源标记。
        audio = out[i].audio.copy()
        audio[sl] += _fade_regions(z, r, voiced, fade_ms=engine.config.fade_ms)
        added = [(a + s, a + e) for s, e in voiced]
        out[i] = replace(
            out[i],
            audio=audio,
            clips=_clips(out[i].clips, added),
            origins=tuple(
                dict.fromkeys(
                    (
                        *out[i].origins,
                        "spleeter:confirmed_residual_words",
                        *(("voxlock:residual_owner_check",) if used_remix else ()),
                    )
                )
            ),
        )
        edits.extend(added)
    return out, edits
