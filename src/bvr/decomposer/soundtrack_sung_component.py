"""用文件内独立的角色参考，从已确立的说话人 track 里剔除歌声喵。"""

from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..audio import normalize_level
from ..timeline import merge_intervals
from .audio_ops import _embed_engine_bounded, _frame_activity_intervals
from .soundtrack_cues import spoken_cues
from .soundtrack_gaps import overlap
from .sung_evidence import correlation, scores
from .sung_transfer_wave import shared_singer, split_with_roles, sung_parts

# 标明该 track 的音频曾把歌声成分剥回 song。
ORIGIN = "soundtrack:sung_component"


def confirmed_singer(engine, prior, vocal, reader, singer):
    """用读者/歌手的参考 prompt 复核 `prior` 中的歌声成分，通过则返回该成分，否则 `None`。"""
    r = engine.sample_rate
    norm = np.linalg.norm
    # 四路输入任一近乎静音就没法做角色判别。
    if min(norm(prior), norm(vocal), norm(reader), norm(singer)) < 1e-6:
        return None
    vec = lambda z: _embed_engine_bounded(engine, normalize_level(z), r)
    a, b = vec(reader), vec(singer)
    roles = []
    # prior 和 vocal 两个来源，各自用 pair / wideband 两种模型做角色分离，共 4 次。
    for source in (prior, vocal):
        for alternate, model in enumerate((engine._pair_separator, engine._wideband)):
            result = split_with_roles(engine, source, reader, singer, model, alternate)
            if result is None:
                return None
            u, v = result
            # 两路都得有足够能量且互不相关；同一来源在不同模型下的结果也要稳定一致。
            if (
                min(norm(u), norm(v)) < 0.10 * norm(source)
                or abs(correlation(u, v)) > 0.45
            ):
                return None
            if (
                roles
                and min(correlation(roles[0][i], q) for i, q in enumerate(result))
                < 0.60
            ):
                return None
            roles.append(result)
    # 首尾两次分离的结果要分别贴近 reader/singer 的参考，且分差过一致性阈值。
    for u, v in (roles[0], roles[-1]):
        d, s = vec(u), vec(v)
        if (
            min(d @ a, s @ b) < 0.24
            or min(d @ (a - b), s @ (b - a))
            < engine.config.extraction_consistency_margin
        ):
            return None
    part = shared_singer(prior, roles)
    if norm(part) < 0.12 * norm(prior):
        return None
    part = sung_parts(engine, part)
    if norm(part) < 0.07 * norm(prior):
        return None
    # 再复核真正的输出成分，而不只是分离模型给出的较干净代理；同时确认 reader 一侧没被削弱。
    v = vec(part)
    other = prior - part
    if (
        v @ b < 0.24
        or v @ (b - a) < engine.config.extraction_consistency_margin
        or correlation(other, roles[0][0]) < correlation(prior, roles[0][0])
    ):
        return None
    return part


def remove_sung_components(engine, state, tracks, song):
    """扫描各 track 的 clip，把文件内歌声参考确认过的歌唱成分搬回 song 并从 speech 扣除。"""
    rate = engine.sample_rate
    spans = state.vocal_music_intervals
    if not spans or engine._pair_separator is None or engine._wideband is None:
        return tracks, song, []
    # 从已知歌唱区间里挑干净的参考片段（>= 1.2 秒、非静音、几乎没有 speech 混入）。
    refs = []
    for a, b in spans:
        if b - a < 1.2:
            continue
        lo, hi = round(a * rate), round(b * rate)
        p = song[lo:hi]
        if (
            not len(p)
            or np.linalg.norm(p) < 1e-6
            or any(
                np.linalg.norm(t.audio[lo:hi]) > 0.12 * np.linalg.norm(p)
                for t in tracks
            )
        ):
            continue
        refs.append((a, b, p[: 5 * rate]))
    if not refs:
        return tracks, song, []
    out = list(tracks)
    moves = []
    cues = None
    for i, t in enumerate(tracks):
        for a, b, _ in t.clips:
            # 只在 2.5 秒内有歌唱参考、clip 够长（>= 1.35 秒）且本身不落在歌唱区间时才查。
            neighbors = [(s, h, z) for s, h, z in refs if max(s - b, a - h) <= 2.5]
            if (
                not neighbors
                or b - a < 1.35
                or any(overlap(a, b, s, h) for s, h in spans)
            ):
                continue
            # `cues` 懒加载，省得整批都没命中还白算一次。
            if cues is None:
                cues = spoken_cues(engine, tracks)
            known = [
                c
                for c in cues
                if c.owner == i and (c.hi <= round(a * rate) or c.lo >= round(b * rate))
            ]
            if not known:
                continue
            # 取最长的已知读数片段作 reader 参考，取最近的歌唱参考作 singer 参考。
            c = max(known, key=lambda c: c.hi - c.lo)
            reader = t.audio[c.lo : min(c.hi, c.lo + 5 * rate)]
            _, _, singer = min(neighbors, key=lambda q: max(q[0] - b, a - q[1]))
            tag = scores(engine, singer)
            # 参考本身更像语音而不是歌声，就不能拿它当歌手模板。
            if tag["speech"] > 0.75 and tag["singing"] < 0.15:
                continue
            # 把 clip 切成不超过 5 秒的小段逐段处理，避免长片段角色漂移。
            for l, h in pairwise(np.linspace(a, b, ceil((b - a) / 5) + 1)):
                if h - l < 1.35:
                    continue
                sl = slice(round(l * rate), round(h * rate))
                moved = confirmed_singer(
                    engine, out[i].audio[sl], state.vocals_scaled[sl], reader, singer
                )
                if moved is None:
                    continue
                active = _frame_activity_intervals(moved, rate)
                if not active:
                    continue
                # 第一次真搬动才复制 song；之后复用已复制版本。
                if not moves:
                    song = song.copy()
                audio = out[i].audio.copy() if out[i] is t else out[i].audio
                audio[sl] -= moved
                song[sl] += moved
                out[i] = replace(
                    out[i],
                    audio=audio,
                    origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
                )
                moves.extend((float(l + s), float(l + e)) for s, e in active)
    return out, song, merge_intervals(moves)
