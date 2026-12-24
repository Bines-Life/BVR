"""在已建立的说话人 clip 内，把很轻的对白从背景里找回来喵。只补 clip 内部原有的非零位置，不碰空白。"""

from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .soundtrack_gaps import diarized_segments, overlap
from .sung_evidence import correlation, scores

# 写入候选来源的标签，表示这段音频是从背景确认的轻微对白喵。
ORIGIN = "soundtrack:confirmed_faint_turn"


def _matched_lane(lanes, old, anchors):
    """从分离器输出的多条 lane 里挑出与原轨道最一致的那条，返回波形；没有明显胜者时返回 `None`喵。"""
    if lanes is None or len(lanes) < 2:
        return None
    matches = np.array([[correlation(z[sl], old[sl]) for sl in anchors] for z in lanes])
    # 几乎静音的拷贝也可能有完美的余弦相似度，但它解释不了这条轨道上已有的衰减信号喵。
    explained = np.array(
        [
            [
                float(z[sl] @ old[sl]) / max(1e-10, float(old[sl] @ old[sl]))
                for sl in anchors
            ]
            for z in lanes
        ]
    )
    # 用解释比例对匹配分做软性折扣：解释不到 0.6 的部分按比例扣分。
    matches *= np.clip(explained / 0.6, 0, 1)
    winner = int(matches.mean(axis=1).argmax())
    others = np.delete(matches, winner, axis=0).max(axis=0)
    # 每个 anchor 上都要绝对匹配 ≥ 0.48，且比第二名至少高 0.20，否则不认这个赢家喵。
    if np.any(matches[winner] < 0.48) or np.any(matches[winner] - others < 0.20):
        return None
    return lanes[winner]


def _shared_residual(two, three, prior, background):
    """从两套分离估计里各扣掉已有轨道，取两者共同支持的部分投影到 `background` 上喵。"""

    def spec(z):
        """计算短时傅里叶频谱喵。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    # 两个估计必须彼此同相、也都与残差同相；投影到残差本身上，既保留时序又限制搬运量喵。
    old = spec(prior)
    a = spec(two) - old
    b = spec(three) - old
    x = spec(background)
    smooth = lambda z: uniform_filter(z, size=(3, 5), mode="nearest")
    power = np.maximum(1.0e-13, smooth(abs(x) ** 2))
    agreement = smooth((a * b.conj()).real) / np.sqrt(
        np.maximum(1.0e-18, smooth(abs(a) ** 2) * smooth(abs(b) ** 2))
    )
    ga, gb = [smooth((v * x.conj()).real) / power for v in (a, b)]
    # 一致性低于 0.4 完全不信，超过 0.85 才给满权重；同时两路增益都不能太弱。
    evidence = np.clip((agreement - 0.4) / 0.45, 0, 1) * np.clip(
        np.minimum(ga, gb) / 0.13, 0, 1
    )
    mask = np.clip((ga + gb) / 2, 0, 1) * evidence
    return istft(x * mask, nperseg=512, noverlap=384)[1][: len(prior)].astype("float32")


def _proposals(state, tracks, mix, segments, r):
    """筛出可补的 diarization 区段，逐条 yield `(轨道下标, 起, 止, anchors)`喵。"""
    for q in segments:
        a, b = max(0, q.start), min(len(mix) / r, q.end)
        # 时长 1~6 秒，不能与人声+音乐或未分类区间重叠，旁边也不能有别的说话人压着喵。
        if not 1.0 <= b - a <= 6 or any(
            overlap(a, b, s, h) > 0
            for s, h in (*state.vocal_music_intervals, *state.unclassified_intervals)
        ):
            continue
        if any(
            z.speaker != q.speaker and overlap(a, b, z.start, z.end) > 0.05
            for z in segments
        ):
            continue
        sl = slice(round(a * r), round(b * r))
        eligible = []
        for i, t in enumerate(tracks):
            anchors = merge_intervals(
                [
                    (max(a, s), min(b, h))
                    for s, h, _ in t.clips
                    if overlap(a, b, s, h) >= 0.18
                ]
            )
            # 至少两段锚点、每段不超过 0.90 秒，才足以约束这条轨道。
            if len(anchors) >= 2 and all(y - x <= 0.90 for x, y in anchors):
                eligible.append((i, anchors))
        # 必须是唯一一条轨道满足条件，归属才没有歧义。
        if len(eligible) != 1:
            continue
        i, anchors = eligible[0]
        old = tracks[i].audio[sl]
        power = np.linalg.norm(old)
        # 该区段已有能量要在混合能量的 5%~52% 之间：太少没有证据，太多就不算“轻微”喵。
        if not 0.05 * np.linalg.norm(mix[sl]) < power < 0.52 * np.linalg.norm(mix[sl]):
            continue
        if any(
            np.linalg.norm(t.audio[sl]) > 0.08 * power
            for j, t in enumerate(tracks)
            if j != i
        ):
            continue
        yield i, a, b, anchors


def restore_faint_turns(engine, state, mix, tracks, diar, song):
    """对已建立 clip 内的轻微对白做补全，返回 `(轨道列表, 被改动的区间列表)`喵。"""
    r = engine.sample_rate
    out = list(tracks)
    moved = []
    # 需要成对+宽带分离器以及 diarizer；且至少有一条轨道带两个以上 0.18~0.90 秒的 clip喵。
    if (
        engine._pair_separator is None
        or engine._wideband is None
        or engine._diarizer is None
        or not any(
            sum(0.18 <= b - a <= 0.90 for a, b, _ in t.clips) >= 2 for t in tracks
        )
    ):
        return tracks, moved
    original = diar[1] or diarized_segments(engine, mix)
    for i, a, b, anchors in _proposals(state, tracks, mix, original, r):
        if any(overlap(a, b, s, h) > 0 for s, h in moved):
            continue
        # 分离的是未改动的原始混合，并在两端多带一点上下文让模型跟上声音；
        # 锚点一致并不能说明锚点之间缺的音节归谁，所以后面还要逐段验证喵。
        pad = min(2.5, b - a)
        lo = max(0, round((a - pad) * r))
        hi = min(len(mix), round((b + pad) * r))
        sl = slice(round(a * r), round(b * r))
        core = slice(sl.start - lo, sl.stop - lo)
        block = mix[lo:hi]
        prior = tracks[i].audio[lo:hi]
        refs = [slice(round(s * r) - lo, round(h * r) - lo) for s, h in anchors]
        aa = _matched_lane(engine._pair_separator.separate(block), prior, refs)
        if aa is None:
            continue
        bb = _matched_lane(engine._wideband.separate(block), prior, refs)
        # 两套分离在核心区要高度一致，且原轨道不能已经接近宽带估计（那样就没什么可补）喵。
        if (
            bb is None
            or correlation(aa[core], bb[core]) < 0.75
            or np.linalg.norm(prior[core]) > 0.77 * np.linalg.norm(bb[core])
        ):
            continue
        # 两路结果都必须是干净的说话声，不能是歌或音乐。
        if not all(
            (tag := scores(engine, y[core]))["speech"] > 0.80
            and max(tag["singing"], tag["music"]) < 0.40
            for y in (aa, bb)
        ):
            continue
        # 背景 = 原始块 - 已归入 song 的部分 - 所有轨道已有音频，剩下的才是可搬运的加性残差喵。
        background = (
            block
            - song[lo:hi]
            - sum((t.audio[lo:hi] for t in tracks), start=np.zeros_like(block))
        )
        delta = _shared_residual(aa, bb, prior, background)[core]
        updated = out[i].audio.copy()
        spans = []
        for start, end in anchors:
            region = slice(round(start * r), round(end * r))
            current = tracks[i].audio[region]
            extra = delta[region.start - sl.start : region.stop - sl.start].copy()
            # diarizer 的段落可能跨过换了人的地方，绝不拿两侧来填无人认领的空白，
            # 导出 clip 内部的静音也算空白，同样保持为 0喵。
            extra[current == 0] = 0
            # 补充量不到原有能量的 14% 就没意义，忽略。
            if np.linalg.norm(extra) <= 0.14 * np.linalg.norm(current):
                continue
            updated[region] += _fade_regions(
                extra, r, [(0, len(extra) / r)], fade_ms=engine.config.fade_ms
            )
            spans.append((start, end))
        if spans:
            out[i] = replace(
                out[i],
                audio=updated,
                origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
            )
            moved.extend(spans)
    return out, moved
