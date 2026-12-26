"""在已验证的口语迁移之后，定位并核验残差里的重复对话喵。"""

from dataclasses import replace

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded, _fade_regions
from .soundtrack_copy_wave import conform_to_song, corroborated
from .soundtrack_cues import anchored_cues, spoken_cues
from .soundtrack_gaps import diarized_segments, overlap
from .sung_evidence import correlation

# 标明该 track 的音频来自残差副本回收。
ORIGIN = "soundtrack:residual_copy"


def _events(dry, wet, cues, start, stop, rate):
    """从两套 diarization 里找出 `[start, stop]` 内与已有说话人重叠的短事件，逐个 yield 起止时间。"""
    def inside(z):
        """事件是否完整落在窗口内且时长在 0.32~1.6 秒之间。"""
        return start <= z.start < z.end <= stop and 0.32 <= z.end - z.start <= 1.6

    # 只考虑原始视图里能锚定到同说话人干净片段、且确实和别人重叠的段。
    for q in dry:
        if not inside(q) or not anchored_cues(dry, q.speaker, cues, rate):
            continue
        if not any(
            z.speaker != q.speaker and overlap(q.start, q.end, z.start, z.end) >= 0.3
            for z in dry
        ):
            continue
        # 湿视图里还得有一个同样被锚定、重叠度达到两者较长一方 65% 的对应事件。
        if any(
            inside(z)
            and overlap(q.start, q.end, z.start, z.end)
            >= 0.65 * max(q.end - q.start, z.end - z.start)
            and anchored_cues(wet, z.speaker, cues, rate)
            for z in wet
        ):
            yield q.start, q.end


def _estimate(engine, prior, song, wet, core, own, others):
    """用 2/3 路分离器各自估算副本人声，双路一致后再叠加原始 song 校正；失败返回 `None`。"""
    def affinity(z):
        """返回 `z` 与本说话人参考的第二高相似度，以及和他人参考的最高相似度。"""
        vec = _embed_engine_bounded(
            engine, normalize_level(z), engine.sample_rate
        )
        # 必须有两段独立的干净 turn 支持同一个 owner；其他已有说话人不能和这第二票一样像。
        votes = sorted((float(c.vector @ vec) for c in own), reverse=True)
        return votes[1], max((float(c.vector @ vec) for c in others), default=-1.0)

    lanes = []
    # 先后用 pair 和 wideband 分离器；二者输出数量不对就直接放弃。
    for count, model in ((2, engine._pair_separator), (3, engine._wideband)):
        outputs = model.separate(song)
        if outputs is None or len(outputs) != count:
            return None
        scores = [affinity(z[core]) for z in outputs]
        i = max(range(len(outputs)), key=lambda j: scores[j][0])
        # 胜出声道至少 0.30，且要甩开其他声道和他人参考一个 consistency margin。
        rival_vote = max(v[0] for j, v in enumerate(scores) if j != i)
        if (
            scores[i][0] < 0.30
            or scores[i][0] - max(rival_vote, scores[i][1])
            < engine.config.extraction_consistency_margin
        ):
            return None
        lanes.append(outputs[i])
        if len(lanes) == 1:
            rival = outputs[1 - i]
    # 两个分离器给出的声道核心要相关 >= 0.70，且原始 song 里确实支持这次修正。
    target = (lanes[0] + lanes[1]) * 0.5
    if correlation(lanes[0][core], lanes[1][core]) < 0.70 or not corroborated(
        prior[core], song[core], rival[core], engine.sample_rate
    ):
        return None
    delta = conform_to_song(prior, song, wet, target, rival)[core]
    match, other = affinity(delta)
    # 校正后的副本仍须贴近本人、远离婚声，并且更接近目标声道而非对手声道。
    if (
        match < engine.config.music_first_speaker_similarity - 0.12
        or match - other < engine.config.extraction_consistency_margin
        or correlation(delta, target[core]) - correlation(delta, rival[core]) < 0.18
    ):
        return None
    return delta


def restore_residual_copy(engine, state, mix, tracks, song):
    """把 song 里与已迁移说话人 clip 重叠的残余副本搬回 speech，返回更新后的 tracks、song 和搬动区间。"""
    eligible = [
        i for i, t in enumerate(tracks) if "soundtrack:verified_repeat" in t.origins
    ]
    if not eligible or any(
        m is None for m in (engine._diarizer, engine._pair_separator, engine._wideband)
    ):
        return tracks, song, []
    rate = engine.sample_rate
    # 只处理歌唱区间里与候选 track 的 clip 重叠超过 0.32 秒的部分。
    regions = [
        (a, b)
        for a, b in state.vocal_music_intervals
        if any(
            overlap(a, b, s, h) > 0.32 for i in eligible for s, h, _ in tracks[i].clips
        )
    ]
    if not regions:
        return tracks, song, []
    cues = [
        c
        for c in spoken_cues(engine, tracks)
        if not any(overlap(a, b, c.lo / rate, c.hi / rate) for a, b in regions)
    ]
    # 每个候选说话人至少要有两段互不重叠的干净 cue 当身份锚点。
    owners = {}
    for i in eligible:
        own = []
        for c in cues:
            if c.owner == i and all(c.hi <= d.lo or c.lo >= d.hi for d in own):
                own.append(c)
        if len(own) >= 2:
            owners[i] = own
    if not owners:
        return tracks, song, []
    # 其他 turn 留作身份锚点；每个整文件视图只做一次 diarization，哪怕有多个候选片段。
    dry, wet = state.vocals_scaled.copy(), mix.copy()
    for a, b in regions:
        # 干视图用人声 stem 替换掉待查区间；湿视图再从原始 mix 里减掉所有 track 音频。
        sl = slice(round(a * rate), round(b * rate))
        dry[sl] = song[sl]
        for t in tracks:
            wet[sl] -= t.audio[sl]
    groups = diarized_segments(engine, dry), diarized_segments(engine, wet)
    moves = []
    out = list(tracks)
    for a, b in regions:
        lo, hi = round(a * rate), round(b * rate)
        for i, own in owners.items():
            for s, h in _events(*groups, own, a, b, rate):
                # 必须落在该 track 已有的 clip 里，且没被本轮搬过、也不跟别人的 clip 重叠。
                if not any(l <= s < h <= u for l, u, _ in out[i].clips) or any(
                    overlap(s, h, l, u) for l, u in moves
                ):
                    continue
                if any(
                    overlap(s, h, l, u)
                    for j, t in enumerate(tracks)
                    if j != i
                    for l, u, _ in t.clips
                ):
                    continue
                # 估计窗口在事件两侧各留 0.40 秒余量，但不越出当前检索区间。
                start, end = round(s * rate), round(h * rate)
                l, u = (
                    max(lo, start - round(0.4 * rate)),
                    min(hi, end + round(0.4 * rate)),
                )
                core = slice(start - l, end - l)
                delta = _estimate(
                    engine,
                    out[i].audio[l:u],
                    song[l:u],
                    wet[l:u],
                    core,
                    own,
                    [c for c in cues if c.owner != i and (c.hi <= lo or c.lo >= hi)],
                )
                if delta is None:
                    continue
                # 搬回的波形整段淡入淡出，同时对 speech 加、对 song 减，两边等量。
                delta = _fade_regions(
                    delta, rate, [(0, len(delta) / rate)], fade_ms=engine.config.fade_ms
                )
                audio = out[i].audio.copy()
                audio[start:end] += delta
                # 第一次搬动才复制 song，避免每段都整条拷贝。
                if not moves:
                    song = song.copy()
                song[start:end] -= delta
                out[i] = replace(
                    out[i],
                    audio=audio,
                    origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
                )
                moves.append((s, h))
    return out, song, moves
