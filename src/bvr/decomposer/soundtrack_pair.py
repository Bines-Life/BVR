"""用互相独立的波形估计来分清同处一个 vocal bus 里的两个声音喵。分不清就宁可返回 `None`。"""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded
from .soundtrack_cues import Cue
from .sung_evidence import correlation, scores


def _same_turn(engine, full, c, d):
    """判断两条 cue 是否属于同一段连续说话：时间相邻、diarizer 只认一个说话人、音色也一致喵。"""
    a, b = sorted((c, d), key=lambda z: z.lo)
    r = engine.sample_rate
    # 间隔超过 0.15 秒或合起来超过 8 秒，就不当作同一回合。
    if engine._diarizer is None or abs(a.hi - b.lo) > r * 0.15 or b.hi - a.lo > r * 8:
        return False
    clipped = full[a.lo : b.hi]
    diar = engine._diarizer.process(normalize_level(clipped), r)
    segs = diar.raw_segments or diar.segments
    labels = {s.speaker for s in segs}
    # 整段只能有一个 diarizer 说话人，而且两条 cue 的 embedding 得够像喵。
    if len(labels) != 1:
        return False
    if a.vector @ b.vector < engine.config.music_first_speaker_similarity:
        return False
    return all(
        sum(
            max(0, min(s.end, (z.hi - a.lo) / r) - max(s.start, (z.lo - a.lo) / r))
            for s in segs
        )
        > min(0.32, 0.55 * (z.hi - z.lo) / r)
        for z in (a, b)
    )


def separate_roles(
    engine,
    full,
    v,
    cues: list[Cue],
    lo: int,
    hi: int,
    active: list[int],
    song_refs,
    tracks,
    proposals=None,
):
    """确定 `v` 里哪条 lane 是对白、哪条是演唱者，返回 `(owner, 对白, 演唱, 是否确认在唱)` 或 `None`喵。"""
    rate = engine.sample_rate
    x = full[lo:hi]
    # 只考虑窗口外、而且（若给了 active）属于活跃轨道的 cue。
    cues = [
        c
        for c in cues
        if (c.hi <= lo or c.lo >= hi) and (not active or c.owner in active)
    ]
    if (
        not cues
        or engine._pair_separator is None
        or engine._wideband is None
        or engine._extractor is None
        or len(v) < rate * 1.35
    ):
        return None
    pair = engine._pair_separator.separate(v)
    if proposals is not None:
        proposals["pair"] = pair
    if pair is None or len(pair) != 2:
        return None
    energy = np.linalg.norm(pair, axis=1)
    # 两条 lane 都得有足够能量，而且彼此不能太像（太像说明没真正分开）喵。
    if energy.min() < 0.16 * np.linalg.norm(v) or abs(correlation(*pair)) > 0.40:
        return None
    alt = engine._wideband.separate(v)
    if proposals is not None:
        proposals["alternate"] = alt
    if alt is None:
        return None
    agreement = np.array([[correlation(lane, q) for q in alt] for lane in pair])
    witnesses = np.argmax(agreement, axis=1)
    # 两条 lane 要各自匹配到 alt 里不同的通道，且匹配度不低于 0.68喵。
    if (
        witnesses[0] == witnesses[1]
        or min(agreement[i, k] for i, k in enumerate(witnesses)) < 0.68
    ):
        return None
    vectors = [
        _embed_engine_bounded(engine, normalize_level(z), rate) for z in pair
    ]
    opts = []
    for j in range(2):
        k = 1 - j
        for cue in cues:
            score = float(vectors[j] @ cue.vector)
            margin = score - float(vectors[k] @ cue.vector)
            # lane j 必须足够像某条 cue，且明显比另一条 lane 更像。
            if score >= 0.23 and margin > 0.12:
                opts.append((margin, score, j, cue))
    if not opts:
        return None
    opts.sort(reverse=True, key=lambda item: item[:2])
    diff, _, j, cue = opts[0]
    k = 1 - j
    # 分数接近的次优选项若指向别的 lane 就直接放弃；指向同一说话人的另一回合则合并 cue喵。
    for z in opts[1:]:
        if diff - z[0] >= engine.config.extraction_consistency_margin:
            break
        if z[2] != j:
            return None
        if z[3].owner != cue.owner:
            if not _same_turn(engine, full, cue, z[3]):
                return None
            cue = max((cue, z[3]), key=lambda c: c.hi - c.lo)

    def extract(src):
        """以最终 cue 为参考提取 `src`，不足 4 秒就补零后再裁回原长度喵。"""
        return engine._extractor.extract(
            np.pad(src, (0, max(0, 4 * rate - len(src)))), reference=cue.prompt
        )[: len(src)]

    if scores(engine, pair[j])["speech"] < 0.70:
        return None
    # 要从已活跃的对白轨里挖走东西，必须先有独立证据证明另一条 lane 确实在唱喵。
    tagged = scores(engine, pair[k])
    sung = tagged["singing"] > max(0.18, tagged["speech"] + 0.06) or any(
        (a >= hi or b <= lo)
        and (
            (
                other @ vectors[k] > 0.45
                and other @ vectors[k] - other @ vectors[j] > 0.18
            )
            or (
                confidence > 0.35
                and other @ vectors[k] > 0.30
                and other @ (vectors[k] - vectors[j]) > 0.08
            )
        )
        for a, b, other, confidence in song_refs
    )
    # 即使目标提取器偏向声音更大的那一方，两条不同的已导出轨道加两个独立的盲分离模型
    # 也可能共同佐证演唱者身份，这时可以跳过提取器的一致性检查喵。
    old_pair = (
        len(active) == 2
        and sung
        and correlation(tracks[cue.owner].audio[lo:hi], pair[j]) > 0.80
        and any(
            i != cue.owner and correlation(tracks[i].audio[lo:hi], pair[k]) > 0.75
            for i in active
        )
    )
    if not old_pair:
        # 从完整混合和人声两路分别提取，结果都要更像 lane j，且领先 lane k 至少 0.12喵。
        for src in (x, v):
            resp = extract(src)
            a = correlation(resp, pair[j])
            b = correlation(resp, pair[k])
            if a < 0.48 or a - b < 0.12:
                return None
    return cue.owner, pair[j], pair[k], bool(sung)


def competing_song(guide, voice, singer):
    """按 Wiener 掩码从 `guide` 里保留与 `singer` 竞争、并压制 `voice` 的成分，返回 float32 波形喵。"""

    def spec(z):
        """计算短时傅里叶频谱喵。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    v = abs(spec(voice)) ** 2
    s = abs(spec(singer)) ** 2
    # 功率域掩码 s / (v + s)，加 1e-12 防止除零。
    kept = spec(guide) * s / (v + s + 1e-12)
    return istft(kept, nperseg=512, noverlap=384)[1][: len(guide)].astype("float32")
