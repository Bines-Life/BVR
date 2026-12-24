"""检测可变人数的分离器是不是把同一个人的波形输出了两次喵。

只有正相干、并且被另一个模型证实确实是同一个可听声源的片段对才会被合并，哼，别想蒙混过关。
"""

import numpy as np

from ..audio import normalize_level
from .recursive_four import affinity


def combine_duplicate(engine, dry: np.ndarray, seeds: np.ndarray) -> np.ndarray | None:
    """只合并正相干、且被证实是同一个可听声源的片段，返回合并后的 seeds，否则返回 None。"""
    # 只处理恰好 5 个 seed 的情形，其他数量不归本函数管喵。
    if len(seeds) != 5:
        return None
    # 取严格上三角的 affinity，找出最相似的一对，对角线和对称项都排除掉。
    mat = np.triu(affinity(seeds, seeds), 1)
    a, b = np.unravel_index(mat.argmax(), mat.shape)
    # 相干度不到 0.35 说明这两段根本不像同一个波形，别硬凑啦。
    if mat[a, b] < 0.35:
        return None
    pair = seeds[[a, b]]
    # 候选对分成两半后各自也必须正相干（>= 0.20），否则可能只是拼接巧合。
    if any(
        affinity(half[:1], half[1:])[0, 0] < 0.20
        for half in np.array_split(pair, 2, axis=1)
    ):
        return None
    # 从 dry 里扣掉其他 seed，只留下这一对的声音交给后续两个模型复核。
    other = [k for k in range(len(seeds)) if k not in (a, b)]
    query = dry - seeds[other].sum(0)
    # 0 和 0.8 秒两个 offset 都要通过活动检测，避免单个窗长的偶然结果。
    for offset in (0, round(0.8 * engine.sample_rate)):
        data = engine._diarizer.local_activity([normalize_level(query)], offset)
        if data is None:
            return None
        labels, _, hop = data
        durations = np.sort(labels[0].sum(0) * hop)
        # 需要一段够长的主活动（>= 1.2 秒）且次长活动 <= 0.10 秒，真有两个人的话才不会这么干净。
        if len(durations) < 2 or durations[-2] > 0.10 or durations[-1] < 1.2:
            return None
    # 再换另一个模型，从未经改动的对话里减去所有竞争者后尝试还原这对声音；
    # 如果真存在第二个声音，那保留两个槽位才算合理喵。
    answer = engine._pair_separator.separate(query)
    if (
        answer is None
        or answer.shape != (2, len(query))
        or not np.isfinite(answer).all()
    ):
        return None
    match = affinity(query[None], answer)[0]
    j = int(match.argmax())
    if (
        match[j] < 0.96
        or np.linalg.norm(answer[1 - j]) > 0.25 * np.linalg.norm(query)
        or affinity(pair, answer[j : j + 1]).min() < 0.65
    ):
        return None
    # 匹配度 >= 0.96、另一路能量不超过 0.25 倍、且与原 pair 相干度 >= 0.65，才算真的重复喵。
    reduced = np.delete(seeds, b, axis=0)
    reduced[a] += seeds[b]
    return reduced
