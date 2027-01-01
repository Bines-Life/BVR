"""借用 BVR 现有的提取匹配器，在预留语音上检查声源是否保持连续喵。"""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from ..embedding import l2_normalize
from .audio_ops import _embed_engine_bounded
from .context import _DecomposerContext
from .sung_evidence import correlation
from .types import _SpeechCandidate


def valid_embedding(vector: np.ndarray) -> bool:
    """复核已有轨道时，只能使用完整、有限、非零的声纹。"""
    if (
        not isinstance(vector, np.ndarray)
        or np.ma.isMaskedArray(vector)
        or vector.ndim != 1
        or vector.dtype.kind != "f"
    ):
        return False
    try:
        with np.errstate(over="ignore"):
            l2_normalize(vector)
    except ValueError:
        return False
    return True


def _positions(length: int, centers: np.ndarray, width: int) -> np.ndarray:
    """把帧中心展开成大、小为 `width` 的采样位置，并裁到 `[0, length)` 范围内喵。"""
    # 没有中心帧就返回空索引，省得后面越界
    if not len(centers):
        return np.empty(0, dtype=np.intp)
    indices = centers[:, None] + np.arange(width) - width // 2
    return indices[(indices >= 0) & (indices < length)]


def holds_identity(
    engine: _DecomposerContext,
    candidates: list[_SpeechCandidate],
    rows: np.ndarray,
    centers: np.ndarray,
    hop: float,
    *,
    strict: bool = False,
) -> bool:
    """用两段交叉认证确认每个候选在预留语音上仍是同一把声音，返回布尔值喵。"""
    # 复用 BVR 的提取一致性测试，跑两遍：每份 enrollment 只包含独立检测器
    # 判定为单独一人的帧，在另一半上测试，并与其他每个人的同一半做对比
    halves = []
    width = round(hop * engine.sample_rate)
    for c, row in zip(candidates, rows, strict=True):
        # 只看该候选主槽位上恰好只有一人活跃的帧
        selected = (row.sum(axis=1) == 1) & row[
            :, int(np.argmax(row.sum(axis=0)))
        ].astype(bool)
        active = c.audio[_positions(len(c.audio), centers[selected], width)]
        # 活跃片段不足 1.2 秒，样本太少没法做可靠比对
        if len(active) < 1.2 * engine.sample_rate:
            return False
        excerpts = [normalize_level(a) for a in np.array_split(active, 2)]
        if strict and any(not np.any(a) for a in excerpts):
            return False
        pair = [_embed_engine_bounded(engine, a, engine.sample_rate) for a in excerpts]
        if strict and any(
            not valid_embedding(v) or v.shape != candidates[0].embedding.shape
            for v in pair
        ):
            return False
        halves.append(pair)
    for i, (early, late) in enumerate(halves):
        # 前后两半互为 enrollment/test，两个方向都要过一致性检查
        for own, other, epoch in ((early, late, 1), (late, early, 0)):
            rivals = [pair[epoch] for j, pair in enumerate(halves) if j != i]
            score, competitor, margin = engine._target_match(own, other, rivals)
            if strict and (
                not all(
                    isinstance(value, (float, np.floating)) and np.isfinite(value)
                    for value in (score, competitor, margin)
                )
                or max(abs(score), abs(competitor)) > 1.00001
                or not np.isclose(margin, score - competitor, atol=1e-6)
            ):
                return False
            if not engine._match_passes_consistency(score, margin):
                return False
    return True


def retained_voice_with_interjection(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate] | None,
    candidates: list[_SpeechCandidate],
    labels: np.ndarray,
    centers: np.ndarray,
    hop: float,
) -> bool:
    """确认短促打断者是否只是插话，主线说话人仍独立提取且持续存在喵。

    对比双方时必须使用完全相同的重叠时刻，长段未被中断的短语不能当作
    短声音的证据，那对不上号啦。
    """
    # 只处理「一位已知引导者 + 两位候选」这种特定形态
    if not guides or len(guides) != 1 or len(candidates) != 2:
        return False
    guide = guides[0].audio
    aff = [correlation(guide, c.audio) for c in candidates]
    j = int(np.argmax(aff))
    # 主导候选必须与引导者高度相关，另一个候选则几乎不相关
    if aff[j] < 0.955 or abs(aff[1 - j]) > 0.13:
        return False
    original, stay, join = [
        row.sum(axis=1) for row in (labels[0], labels[j + 1], labels[2 - j])
    ]
    width = round(hop * engine.sample_rate)
    solo = _positions(
        len(x), centers[(original == 1) & (stay == 1) & (join == 0)], width
    )
    both = _positions(
        len(x), centers[(original == 2) & (stay == 1) & (join == 1)], width
    )
    # solo 是只有主线说话人的帧，both 是两人同时出现的帧；两种都得够长
    primary, child = candidates[j].audio, candidates[1 - j].audio
    if (
        len(solo) < engine.sample_rate
        or len(both) < 1.2 * engine.sample_rate
        or correlation(primary[solo], x[solo]) < 0.95
    ):
        return False
    vectors = []
    for pos in np.array_split(both, 2):
        # 向旧引导者做标量投影时，主线上的能量占比至少 80%，插话者至多 4%
        main = correlation(guide[pos], primary[pos])
        rival = correlation(guide[pos], child[pos])
        if main <= 0 or main**2 < 0.80 or rival**2 > 0.04:
            return False
        vectors.append(
            [
                _embed_engine_bounded(
                    engine, normalize_level(z[pos]), engine.sample_rate
                )
                for z in (primary, child)
            ]
        )
    # 两半互换方向各验一次，用前半验后半、再用后半验前半
    for a, b in (vectors, vectors[::-1]):
        score, _, margin = engine._target_match(a[1], b[1], [b[0]])
        if (
            score < engine._engine_config.match_threshold
            or not engine._match_passes_consistency(score, margin)
        ):
            return False
    return True
