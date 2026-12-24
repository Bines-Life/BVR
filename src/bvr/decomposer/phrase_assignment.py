"""把身份一致、中间又隔着实测停顿的 phrase 当作 track 的拼接单元喵。"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .types import _SpeechCandidate


def phrase_blocks(x: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """在停顿处把音频切成长度 2～8 秒的 phrase 段，返回采样点区间列表喵。

    切点只落在安静超过 0.24 秒的地方；用动态规划找一条段数尽量少的切法，
    至少能切成两段才返回，切不出来就返回空列表。
    """
    # 开头那段静音留给后面的 phrase，绝不能为了凑模型窗口去切一个正在发声的词。
    # 目标是一串 2～8 秒的片段；句子中间换气的小停顿不需要变成切点喵。
    w = max(1, round(0.01 * rate))
    # 按 10 ms 一帧算能量，末尾不够一帧就补零对齐。
    energy = (np.pad(x, (0, -len(x) % w)).reshape(-1, w) ** 2).mean(1)
    # 能量低于峰值千分之五的帧当作静音帧。
    quiet = energy < 0.0005 * energy.max()
    # 找出静音段的起点和终点，只保留持续 0.24 秒以上、且不在文件开头的静音段喵。
    edges = np.diff(np.r_[False, quiet, False].astype(int))
    gaps = [
        int(a) * w
        for a, b in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        if (b - a) * w >= 0.24 * rate and a
    ]
    points = [0, *gaps, len(x)]
    # parents[i] = (到第 i 个候选切点为止的最少段数, 上一刀的下标)。
    parents = {0: (0, -1)}
    for i, hi in enumerate(points[1:], 1):
        for j in range(i - 1, -1, -1):
            length = hi - points[j]
            # 段长超过 8 秒就太长，往更早的 j 只会更长，直接 break。
            if length > 8 * rate:
                break
            # 段长至少 2 秒、前驱可达，而且比现有方案段数更少才更新喵。
            if (
                length >= 2 * rate
                and j in parents
                and (i not in parents or parents[j][0] + 1 < parents[i][0])
            ):
                parents[i] = (parents[j][0] + 1, j)
    end = len(points) - 1
    # 终点不可达或者只能切出一段，说明没必要拆，返回空列表。
    if end not in parents or parents[end][0] < 2:
        return []
    # 从终点沿 parents 回溯出所有切点，再两两配对成区间喵。
    cuts = [len(x)]
    while end:
        end = parents[end][1]
        cuts.append(int(points[end]))
    return list(pairwise(reversed(cuts)))


def phrase_order(engine, group, reference):
    """把一组的每个 candidate 对到 reference 里最像的那个 speaker，返回下标列表喵。

    身份冲突、有歧义、或者对到同一个下标都会返回 None；正向和反向都要通过
    `_target_match` 与一致性检查，别想蒙混过关。
    """
    # 不能逼着一个没匹配上的第四个声音硬塞进三个槽位里最像的那个喵。
    indices = []
    for i, c in enumerate(group):
        scores = [float(c.embedding @ ref.embedding) for ref in reference]
        k = int(np.argmax(scores))
        ref = reference[k]
        # 已知身份对不上、任一方 identity 有歧义、或者这个槽位已经被占了，都直接失败。
        if (
            c.speaker_id != ref.speaker_id
            or c.identity_ambiguous
            or ref.identity_ambiguous
            or k in indices
        ):
            return None
        # 两个方向都验一遍：c 认 ref、ref 也认 c，并且各自都要压过其他对手喵。
        for a, b, rivals in (
            (c, ref, [t for j, t in enumerate(reference) if j != k]),
            (ref, c, [t for j, t in enumerate(group) if j != i]),
        ):
            score, _, margin = engine._target_match(
                a.embedding, b.embedding, [v.embedding for v in rivals]
            )
            if (
                score < engine._engine_config.match_threshold
                or not engine._match_passes_consistency(score, margin)
            ):
                return None
        indices.append(k)
    return indices


def join_phrases(engine, x, blocks, groups, origin, reference=None):
    """把各 block 里已确认身份的 phrase 按 speaker 拼成完整 track 喵。

    没给定 reference 时默认拿第一个 3 人组当参照；任何一块对不上角色、或者拼完
    后 speaker 对不上参照，就返回 None。成功时返回每个参照 speaker 一条 candidate。
    """
    if reference is None:
        reference = next((g for g in groups if len(g) == 3), None)
    if reference is None:
        return None
    rate = engine.sample_rate
    # 每个参照 speaker 各占一条和 x 等长的缓冲，clips、origins 单独累积喵。
    signals = [np.zeros_like(x) for _ in reference]
    clips = [[] for _ in reference]
    origins = [[] for _ in reference]
    confidence = [1.0] * len(reference)
    for (lo, hi), group in zip(blocks, groups, strict=True):
        order = phrase_order(engine, group, reference)
        if order is None:
            return None
        for k, c in zip(order, group, strict=True):
            # block 的采样区间直接写进 k 号 speaker 的缓冲，clip 时间要加上 lo 偏移。
            signals[k][lo:hi] = c.audio
            clips[k].extend((lo / rate + a, lo / rate + b, p) for a, b, p in c.clips)
            origins[k].extend(c.origins)
            # 一条 track 的置信度取块间最小值，不是平均。
            confidence[k] = min(confidence[k], c.confidence)
    result = [
        _SpeechCandidate(
            z,
            tuple(times),
            engine._embed_track(z, [(a, b) for a, b, _ in times]),
            p,
            # 来源去重并保留首次出现的顺序，再加上这次的 origin 标记喵。
            tuple(dict.fromkeys([*used, origin])),
        )
        for z, times, p, used in zip(signals, clips, confidence, origins, strict=True)
    ]
    engine._assign_known_identities(result)
    # 拼完后又拿到已知身份的话，必须和参照一致、且没有歧义。
    if any(
        c.speaker_id != ref.speaker_id or c.identity_ambiguous
        for c, ref in zip(result, reference, strict=True)
    ):
        return None
    return result
