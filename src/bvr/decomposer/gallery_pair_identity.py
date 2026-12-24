"""两个采样率各观测一次一对通道，用它们裁决撞车的 gallery 认领喵。

native 和 alternate 两条链路给出的名字可能打架，这里只认可在两个采样率
上都分得开、且领先幅度足够大的命名，其余留空当匿名。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..config import EngineConfig
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_rate import _matrix
from .types import _SpeechCandidate


def _separated(scores: np.ndarray, floor: float, margin: float) -> bool:
    """检查 2x2 分数矩阵的对角线是否都过下限、且比非对角线高出 margin。"""
    return bool(
        min(np.diag(scores)) >= max(floor, max(scores[0, 1], scores[1, 0]) + margin)
    )


def _claim(
    profiles: GallerySearchSnapshot,
    cfg: EngineConfig,
    vectors: np.ndarray,
    rankings: list[list[list[dict]]],
    index: int,
    reserved: str | None = None,
) -> dict | None:
    """返回 `index` 通道可采信的 gallery 认领，证据不足返回 None。

    当前采样率的结果必须是普通的 IDENTIFIED 且支持 centered 判定；另一个
    采样率也要认出同一个名字；最后还要确认该名字相对另一通道领先够多。
    `reserved` 是已经分给别的通道的名字，轮到自己时不能重复占用喵。
    """
    owner = rankings[0][index][0]
    name = owner["speaker_id"]
    if name == reserved:
        return None
    # 用来导出的通道需要普通且被印证过的认领；只有另一个采样率的比较
    # 才允许打折扣地放过已验证的同伴。
    first = decide_match(rankings[0][index], cfg)
    if (
        first.status is not RecognitionStatus.IDENTIFIED
        or not profiles.supports_centered(
            vectors[0, index], name, first.threshold, cfg.match_margin
        )
    ):
        return None
    alternatives = [r for r in rankings[1][index] if r["speaker_id"] != reserved]
    if (
        alternatives[0]["speaker_id"] != name
        or decide_match(alternatives, cfg).status is not RecognitionStatus.IDENTIFIED
    ):
        return None
    proto = next(p for row, p in profiles.profiles if row["id"] == name)
    leads = (vectors[:, index] - vectors[:, 1 - index]) @ proto
    # 两个采样率下都必须比同对的另一个通道更贴近该原型
    return owner if min(leads) >= cfg.match_margin else None


def _unsupported_name(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    old: _SpeechCandidate,
    witnesses: np.ndarray,
) -> bool:
    """判断被顶掉的旧名字是否真的撑不住，返回 True 才允许撤销旧认领。"""
    # 被挤掉的旧认领还得在两份声学估计上分别单挑注册样本失败，
    # 并且这个结论与新名字无关喵。
    name = old.speaker_id
    vec = engine._track_identity_embedding(old)
    if name is None or vec is None:
        return False
    top = profiles.search(vec, top_k=1)[0]
    cfg = engine._identity_config
    # 第一名不是旧名字、带了阈值说明、或 centered 判定能支持它，都不能撤
    if (
        top["speaker_id"] != name
        or top["threshold"] is not None
        or top["gallery_threshold"] is not None
        or profiles.supports_centered(vec, name, cfg.match_threshold, cfg.match_margin)
    ):
        return False
    for query in (vec, *witnesses):
        gap = profiles.enrollment_margin(query, name)
        if gap is None or gap >= cfg.match_margin:
            return False
    return True


def match_complement_tracks(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    previous: list[_SpeechCandidate],
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """只在互不相同且可重复的既有波形上，为两个通道共同印证名字喵。

    要求 previous 恰好两条、gallery 至少三人；两条链路在两个采样率下的
    波形/embedding 都要一一对齐且分得开，才交给 `_assign_pair` 命名。
    """
    if len(previous) != 2 or len(profiles) < 3:
        return None
    cfg = engine._identity_config
    # 波形相关的下限取 sqrt(0.5)，即至少解释一半能量
    floor = float(np.sqrt(0.5))
    old_waves = _matrix(previous, voice=False)
    original, shifted = (_matrix(pair, voice=False) for pair in (native, alternate))
    order = np.argmax(original @ old_waves.T, axis=1)
    # 两条通道不能都对齐到同一条旧波形，且三组交叉相关都要分得开
    if order[0] == order[1] or not all(
        _separated(scores, floor, cfg.match_margin)
        for scores in (
            original @ shifted.T,
            original @ old_waves[order].T,
            shifted @ old_waves[order].T,
        )
    ):
        return None
    embeddings = []
    for group in (native, alternate):
        view = []
        for track in group:
            vector = engine._track_identity_embedding(track)
            if vector is None:
                return None
            view.append(l2_normalize(vector))
        embeddings.append(view)
    vectors = np.asarray(embeddings)
    raw = vectors[0] @ vectors[1].T
    centered = profiles.center_embeddings(vectors)
    # 原始向量和 centered 后都要对角明显胜出，缺一个都不给名字
    if not _separated(raw, cfg.match_threshold, 0.0) or not _separated(
        centered[0] @ centered[1].T, cfg.match_threshold, cfg.match_margin
    ):
        return None
    # 最多只有一个名字本来属于另一通道。多留两个 gallery 竞争者，
    # 这样常规的 runner-up margin 才用得上喵。
    rankings = [[profiles.search(v, top_k=3) for v in view] for view in vectors]
    old = [previous[i] for i in order]
    forward = _assign_pair(engine, profiles, old, native, vectors, rankings, raw)
    if forward is not None and all(c.speaker_id for c in forward):
        return forward
    reverse = _assign_pair(
        engine, profiles, old, alternate, vectors[::-1], rankings[::-1], raw.T
    )
    if forward is None:
        return reverse
    if reverse is not None and all(c.speaker_id for c in reverse):
        return reverse
    return forward


def _assign_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    previous: list[_SpeechCandidate],
    estimates: list[_SpeechCandidate],
    vectors: np.ndarray,
    rankings: list[list[list[dict]]],
    raw: np.ndarray,
) -> list[_SpeechCandidate] | None:
    """把 `claims` 落实到 `estimates` 上，生成两条带名字的新 track。

    一个通道已认领时允许另一个通道避开它的名字再试一次；旧名字被换掉需
    要通过 `_unsupported_name`；匿名通道则要求自身相似度也拉开差距喵。
    """
    cfg = engine._identity_config
    claims = [_claim(profiles, cfg, vectors, rankings, i) for i in (0, 1)]
    if claims.count(None) == 1:
        i = claims.index(None)
        peer = claims[1 - i]
        assert peer is not None
        claims[i] = _claim(profiles, cfg, vectors, rankings, i, peer["speaker_id"])
    # 至少得有一条原来是匿名、现在拿到名字，否则这轮没有任何新收获
    if not any(
        c is not None and old.speaker_id is None
        for c, old in zip(claims, previous, strict=True)
    ):
        return None
    result = []
    for i, (claim, old) in enumerate(zip(claims, previous, strict=True)):
        name = claim["speaker_id"] if claim is not None else None
        # 旧名字被换掉，要么新名字站得住，要么旧名字已被证明撑不住
        if (
            old.speaker_id is not None
            and old.speaker_id != name
            and (
                name is not None
                or not _unsupported_name(engine, profiles, old, vectors[:, i])
            )
        ):
            return None
        if claim is None:
            # 匿名通道还要自己胜过对手、兄弟通道和另一采样率的第一名
            rival = max(
                rankings[0][i][0]["score"],
                rankings[1][i][0]["score"],
                raw[0, 1],
                raw[1, 0],
            )
            if raw[i, i] < rival + cfg.match_margin:
                return None
        result.append(
            replace(
                estimates[i],
                speaker_id=name,
                display_name=claim["display_name"] if claim else None,
                identity_score=claim["score"] if claim else None,
                identity_model=cfg.embedding_model,
                identity_ambiguous=claim is None,
                origins=("sepformer:gallery_competing_pair",),
            )
        )
    return result
