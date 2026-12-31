"""对立体声分离提案做波形、语音和身份三重校验喵。

任何一项不过，上游就会把这个提案丢掉，宁可漏也不要把两个人搞混。
"""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded
from .context import _DecomposerContext
from .types import _SpeechCandidate


def simultaneous_frames(
    first: np.ndarray, second: np.ndarray, rate: int, *, peak: float = 0.0
) -> np.ndarray:
    """返回有独立并发能量的 40 ms 帧。可指定输入峰值，排除两条微弱残差。"""
    # 左右声道在相邻对话轮里交替活跃，可能只是一个人在移动；必须抓到同时独立发声的证据。
    size = max(1, round(0.04 * rate))
    stop = len(first) // size * size
    if not stop:
        return np.zeros(0, dtype=bool)
    a, b = (v[:stop].reshape(-1, size) for v in (first, second))
    ea, eb = (np.einsum("ij,ij->i", v, v) for v in (a, b))
    # 两路都要有能量（各自峰值 0.6% 以上），且不能一边强一边弱到 2% 以下。
    both = (ea > max(1e-9, 0.006 * ea.max())) & (eb > max(1e-9, 0.006 * eb.max()))
    both &= np.minimum(ea, eb) > 0.02 * np.maximum(ea, eb)
    # 相关系数平方要低于 0.35，才算两路真的不同源。
    both &= np.einsum("ij,ij->i", a, b) ** 2 < 0.35 * ea * eb
    return both & (np.maximum(ea, eb) > 0.006 * peak)


def _simultaneous(first: np.ndarray, second: np.ndarray, rate: int) -> bool:
    """检查两路波形是否真正同时发声。"""
    size = max(1, round(0.04 * rate))
    both = simultaneous_frames(first, second, rate)
    # 累计至少 0.32 s 同时发声，且得连续 3 帧都能看到。
    return bool(
        np.count_nonzero(both) * size >= 0.32 * rate
        and np.any(both[:-2] & both[1:-1] & both[2:])
    )


def _guide_order(
    guides: list[_SpeechCandidate], recovered: list[_SpeechCandidate], rate: int
) -> list[int] | None:
    """找出提案与原引导轨之间的对应顺序，对不上就返回 `None` 喵。

    只在原 clip 覆盖到的样本上回归：新提案必须解释我们此前已经抽出来的内容，
    包括原本把两个人混在一条里的那种引导轨。
    """
    matched = []
    for guide in guides:
        active = np.flatnonzero(
            np.abs(guide.audio) > 0.001 * np.max(np.abs(guide.audio))
        )
        if not len(active):
            return None
        # 最多取约 64000 个活跃采样做最小二乘，省点时间。
        indices = active[:: max(1, int(np.ceil(len(active) / 64000)))]
        old = guide.audio[indices].astype(np.float64)
        proposals = np.column_stack([c.audio[indices] for c in recovered]).astype(
            np.float64
        )
        coeff, _, rank, _ = np.linalg.lstsq(proposals, old, rcond=None)
        error = old - proposals @ coeff
        # 秩为 0 或残差能量超过原来的 25%，说明提案根本解释不了原来的轨道。
        if rank == 0 or error @ error > 0.25 * (old @ old):
            return None
        correlation = (old @ proposals) / np.maximum(
            1e-12, np.linalg.norm(old) * np.linalg.norm(proposals, axis=0)
        )
        best = int(np.argmax(correlation))
        if correlation[best] <= 0.0 or (
            len(guides) == 2
            and (
                correlation[best] < 0.65
                or correlation[best] - correlation[1 - best] < 0.20
            )
        ):
            return None
        support = (
            abs(proposals[:, best])
            if len(guides) == 2
            else np.max(abs(proposals), axis=1)
        )
        # 最佳提案都托不住的那些样本（低于原信号 5%），累计能量不能超过原信号的 2%。
        missing = old[support < 0.05 * abs(old)]
        if missing @ missing > 0.02 * (old @ old):
            return None
        # 摄影机切换或剪辑可能只在某个短语里交换左右位置，整轨相关性却仍然很高。
        # 这种窗口里如果另一位置被明确识别出来，就保持原有映射不重排。
        if len(guides) == 2 and _local_swap(guide.audio, recovered, best, rate):
            return None
        if (
            guide.speaker_id is not None
            and guide.speaker_id != recovered[best].speaker_id
        ):
            return None
        matched.append(best)
    # 只有一条引导轨时，另一个位置自然就是剩下那个；两条映射到同一位置则视为失败。
    if len(matched) == 1:
        matched.append(1 - matched[0])
    return matched if matched[0] != matched[1] else None


def _local_swap(
    guide: np.ndarray, recovered: list[_SpeechCandidate], best: int, rate: int
) -> bool:
    """按 0.32 s 的窗口逐段看有没有某一段把两个位置明显对调了喵。"""
    size = max(1, round(0.32 * rate))
    stop = len(guide) // size * size
    if not stop:
        return False
    g = guide[:stop].reshape(-1, size)
    energy = np.einsum("ij,ij->i", g, g)
    scores = []
    for c in recovered:
        v = c.audio[:stop].reshape(-1, size)
        denom = np.sqrt(energy * np.einsum("ij,ij->i", v, v))
        scores.append(np.einsum("ij,ij->i", v, g) / np.maximum(1e-12, denom))
    ours, rival = scores[best], scores[1 - best]
    # 窗口内本匹配的相关性被对手压过 0.25 以上、且对手相关超过 0.8，就认定发生了局部交换。
    return bool(
        np.any((energy > 0.01 * energy.max()) & (rival > 0.8) & (rival - ours > 0.25))
    )


def _speech_excerpts(
    engine: _DecomposerContext, c: _SpeechCandidate
) -> np.ndarray | None:
    """把候选的活跃片段切成若干约 1.8 s 的小段，逐段过语音判定后再算 embedding 喵。

    任一段语音概率不够高就返回 `None`；成功时返回形状为 `(段数, embedding 维度)` 的矩阵。
    """
    assert engine._semantic is not None
    rate = engine.sample_rate
    active = np.concatenate(
        [c.audio[round(lo * rate) : round(hi * rate)] for lo, hi, _ in c.clips]
    )
    count = max(2, round(len(active) / (1.8 * rate)))
    # 切完每段还不到 0.75 s 就太短了，embedding 不可靠，宁可不判。
    if len(active) / count < 0.75 * rate:
        return None
    vectors = []
    for excerpt in np.array_split(active, count):
        norm = normalize_level(excerpt)
        assessment = engine._semantic.assess(norm, rate)
        if assessment.speech_probability < max(
            0.65, assessment.interference_probability + 0.10
        ):
            return None
        vectors.append(_embed_engine_bounded(engine, norm, rate))
    return np.stack(vectors)


def _distinct_voices(
    first: np.ndarray, second: np.ndarray, match: float, margin: float
) -> bool:
    """确认两路确实是两个不同的人：各自片段互相同意，且不会串到对方那边喵。"""
    for own, rival in ((first, second), (second, first)):
        # 一个窗口不能给自己作证。每路都要在本位置的其它片段里找到匹配，
        # 同时不能匹配到另一个位置的片段。
        rest = own.sum(axis=0) - own
        own_score = np.sum(own * rest, axis=1) / np.maximum(
            1e-12, np.linalg.norm(rest, axis=1)
        )
        other = rival.sum(axis=0)
        other_score = own @ other / max(1e-12, np.linalg.norm(other))
        if (
            np.any(own_score < match)
            or np.any(other_score >= match)
            or np.any(own_score - other_score < margin)
        ):
            return False
    return True


def _shared_residual(
    old: list[_SpeechCandidate], new: list[_SpeechCandidate], rate: int
) -> bool:
    """否决「把同一段背景信号同时加进两条已抽出的语音」这种情况喵。

    按 0.16 s 分块比较新旧波形之差，两路误差同向且高度相关就说明有共同底噪混进来了。
    """
    size = max(1, round(0.16 * rate))
    stop = len(old[0].audio) // size * size
    if not stop:
        return False
    a, b = (
        (n.audio[:stop] - o.audio[:stop]).reshape(-1, size)
        for o, n in zip(old, new, strict=True)
    )
    ea, eb = (np.einsum("ij,ij->i", v, v) for v in (a, b))
    cross = np.einsum("ij,ij->i", a, b)
    energy = ea + eb
    # 等大反向、和为零的误差属于两路之间互相转移，不算背景泄漏。
    suspect = (energy + 2 * cross > 0.20 * energy) & (
        np.minimum(ea, eb) > 0.04 * energy
    )
    suspect &= cross**2 > 0.80 * ea * eb
    speech_energy = sum(float(c.audio @ c.audio) for c in old)
    return bool(energy[suspect].sum() > max(1e-10, 0.001 * speech_energy))
