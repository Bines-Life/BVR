"""当两套独立分离器对两个角色都给出一致答案时，把演唱段落里的人声词也找回来喵。"""

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded
from .soundtrack_pair import _same_turn
from .sung_evidence import correlation, scores


def _windows(size, rate, duration=1.6):
    """把音频滑窗切分，窗口长约 `duration` 秒、步长为一半宽度，并保证末尾对齐喵。"""
    width = min(size, round(duration * rate))
    step = width // 2
    return [
        slice(i, i + width)
        for i in sorted({*range(0, size - width + 1, step), size - width})
    ]


def _support(y, alt, other, mixture, rate):
    """只在全频带估计和独立估计都认同的位置保留目标，返回约 40ms 粒度的软掩码音频喵。"""
    hop = round(0.04 * rate)
    frames = (len(y) + hop - 1) // hop
    padded = lambda s: np.pad(s, (0, frames * hop - len(s))).reshape(frames, hop)
    a, b, c, v = map(padded, (y, alt, other, mixture))
    norm = lambda q: np.linalg.norm(q, axis=1)
    cross = lambda q: np.sum(a * q, axis=1) / np.maximum(1e-9, norm(a) * norm(q))
    # 三条件同时满足：与两路参考都足够同相，且目标能量不能太弱。
    accepted = (cross(b) > 0.62) & (cross(c) > 0.57) & (norm(a) > 0.18 * norm(v))
    # 通过的总时长不足 0.16 秒就认为没东西可要，整段返回静音。
    if accepted.sum() * hop < 0.16 * rate:
        return np.zeros_like(y)
    # 帧掩码做一次 3 帧膨胀再插值回采样级，避免把字头字尾切碎喵。
    mask = maximum_filter1d(accepted.astype(float), 3, mode="constant")
    return (
        y * np.interp(np.arange(len(y)), (np.arange(frames) + 0.5) * hop, mask)
    ).astype("float32")


def consensus_turn(engine, full, voice, lo, hi, cues, *, known_song, proposals=None):
    """验证 `voice` 里是否藏着与已建立说话人一致的人声，返回 `(owner, 人声, 演唱者, singing 分)` 或 `None`喵。"""
    r = engine.sample_rate
    # 只能拿区间之外的 cue 当参考，否则等于用待测片段自己证明自己。
    eligible = [c for c in cues if c.hi <= lo or c.lo >= hi]
    if (
        not eligible
        or len(voice) < 1.6 * r
        or any(
            z is None
            for z in (engine._pair_separator, engine._wideband, engine._blind_separator)
        )
    ):
        return None
    proposals = proposals or {}
    # 调用方可以传入预算好的分离结果，省得重复跑模型。
    pair = (
        proposals["pair"]
        if "pair" in proposals
        else engine._pair_separator.separate(voice)
    )
    if (
        pair is None
        or len(pair) != 2
        or min(np.linalg.norm(z) for z in pair) < 0.15 * np.linalg.norm(voice)
        or abs(correlation(*pair)) > 0.40
    ):
        return None
    alt = (
        proposals["alternate"]
        if "alternate" in proposals
        else engine._wideband.separate(voice)
    )
    if alt is None:
        return None
    corr = np.array([[correlation(z, y) for y in alt] for z in pair])
    best = corr.argmax(axis=1)
    # 两条 lane 必须各自匹配到 alt 里不同的通道，而且相关性不低于 0.68喵。
    if best[0] == best[1] or min(corr[j, k] for j, k in enumerate(best)) < 0.68:
        return None
    blind = engine._blind_separator.separate(voice)
    opts = []
    emb = lambda z: _embed_engine_bounded(engine, normalize_level(z), r)
    for j in range(2):
        z, singer = pair[j], pair[1 - j]
        if scores(engine, z)["speech"] < 0.85:
            continue
        # 在 blind 的三路流里找与目标最像的一路当独立证人，要求明显像目标、明显不像演唱者。
        peer = max(blind, key=lambda b: correlation(z, b))
        if (
            correlation(z, peer) < 0.73
            or correlation(z, peer) - abs(correlation(singer, peer)) < 0.38
        ):
            continue
        y = _support(z, alt[best[j]], peer, voice, r)
        if np.linalg.norm(y) < 0.60 * np.linalg.norm(z):
            continue
        windows = _windows(len(y), r)
        tags = [
            scores(engine, singer[sl])
            for sl in windows
            if np.linalg.norm(singer[sl]) > 0.12 * np.linalg.norm(singer)
        ]
        # 要单独对伙伴声部做分类：光凭混合声音像人声，并不能证明它是在唱。
        if not any(
            t["singing"] >= 0.18
            and (known_song or t["singing"] > max(0.38, t["speech"] + 0.12))
            for t in tags
        ):
            continue
        vv, vs = emb(y), emb(singer)
        local_views = {}
        for cue in eligible:
            own = float(vv @ cue.vector)
            margin = own - float(vs @ cue.vector)
            if own < 0.23 or margin < 0.04:
                continue
            witness = 0
            for sl in _windows(len(y), r, 2.6):
                # 局部窗里目标太弱或目标相对演唱者不占优，就不值得复核。
                if np.linalg.norm(y[sl]) < 0.35 * np.linalg.norm(
                    singer[sl]
                ) or np.linalg.norm(y[sl]) < 0.22 * np.linalg.norm(y):
                    continue
                # 在每个局部窗重新分离一次，两条 lane 的顺序可能对调，所以按相关性重新认领喵。
                if sl.start not in local_views:
                    local_views[sl.start] = engine._pair_separator.separate(voice[sl])
                local = local_views[sl.start]
                if local is None:
                    continue
                jj = int(np.argmax([correlation(z[sl], u) for u in local]))
                chosen = local[jj]
                rest = local[1 - jj]
                if (
                    correlation(chosen, z[sl]) < 0.78
                    or correlation(rest, singer[sl]) < 0.72
                ):
                    continue
                sub = emb(chosen)
                rival = emb(rest)
                value = float(sub @ cue.vector)
                if value >= 0.28 and value - float(rival @ cue.vector) > 0.12:
                    witness += 1
            # 要么全局余量足够大，要么至少两个局部窗作证，二者有其一即可。
            if witness and (margin > 0.12 or witness >= 2):
                opts.append((own, j, cue, y, max(t["singing"] for t in tags)))
    if not opts:
        return None
    opts.sort(key=lambda opt: opt[0], reverse=True)
    val, j, cue, y, singing = opts[0]
    # 检查排第二及以后的候选：分数接近最优的必须指向同一 lane 和同一说话人，
    # 否则说明有两个人在唱，逻辑上无法只认领其中一个，直接放弃喵。
    for score, k, c, _, _ in opts[1:]:
        if val - score > engine.config.extraction_consistency_margin:
            break
        if k != j or (cue.owner != c.owner and not _same_turn(engine, full, cue, c)):
            return None
        cue = max((cue, c), key=lambda c: c.hi - c.lo)
    # 从已有对白里挖走演唱部分时，要保护整条 speech 估计，包括不确定的帧；
    # 只有全新对白才用严格掩码 `y`喵。
    return cue.owner, y if known_song else pair[j], pair[1 - j], singing
