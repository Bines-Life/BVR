"""验证一个局部替代方案：音乐底下的语音并非一定是两个人在轮流说喵。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._soundscape_taxonomy import family_scores
from ..audio import normalize_level
from ..errors import BvrError
from .context import _DecomposerContext
from .music_image_filter import filter_music_images
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _distinct_voices, _simultaneous, _speech_excerpts
from .types import _SpeechCandidate

# 这种来源的 candidate 表示它来自经过验证的 music overlap 盲分离，不是普通 turn 喵。
MUSIC_PAIR_ORIGIN = "sepformer:verified_music_overlap"


@dataclass
class MusicPair:
    """一对经过验证的语音候选，外加它们分离出的伴奏和是否用了空间解喵。"""

    speakers: list[_SpeechCandidate]
    accompaniment: np.ndarray
    spatial: bool


def verified_music_pair(
    engine: _DecomposerContext,
    mix: np.ndarray,
    side: np.ndarray | None,
    vocals: np.ndarray,
    bed: np.ndarray,
) -> MusicPair | None:
    """尝试从盲分离结果里验出一对可信的 music-overlap 语音，不成立就返回 None 喵。

    做法是：把三路 SepFormer 输出线性拟合回 mix，按与 bed 的相关度挑出音乐那一路、
    另外两路当候选语音；再逐条检查候选确实是 speech 而不是 singing、和 vocal 估计
    足够相关、在重建出的全频带 image 上还认得出是同一个人，而且两个人确实同时出现。
    任何一步不达标都直接放弃，宁可不用也不造证据。
    """
    sep, semantic = engine._blind_separator, engine._semantic
    if sep is None or semantic is None:
        return None
    rate = engine.sample_rate
    # bed 能量几乎为零时不存在什么音乐重叠，直接否定。
    if np.linalg.norm(bed) < 0.03 * np.linalg.norm(mix):
        return None
    try:
        bounded = getattr(sep, "separate_bounded", None)
        raw = (
            bounded(mix, max_seconds=8.0)
            if callable(bounded)
            else sep.separate(mix)
        )
        # 必须正好三路输出，而且每一路长度都和 mix 对齐。
        if len(raw) != 3 or any(len(s) != len(mix) for s in raw):
            return None
        matrix = np.column_stack(raw).astype(np.float64)
        gains, _, rank, _ = np.linalg.lstsq(matrix, mix, rcond=None)
        # 拟合不满秩或者系数出现非有限值，说明这三路解释不了 mix，撤喵。
        if rank != 3 or not np.all(np.isfinite(gains)):
            return None
        images = (matrix * gains).T.astype(np.float32)
        norms = np.linalg.norm(images, axis=1)
        # 任何一路能量小到可以忽略，都不足以当作独立证据。
        if np.min(norms) < 0.025 * np.linalg.norm(mix):
            return None
        # 按与 bed 的余弦相似度排序，最像 bed 的那一路认定为音乐。
        affinity = (images @ bed) / (norms * max(np.linalg.norm(bed), 1e-12))
        order = np.argsort(affinity)
        music = int(order[-1])
        voices = list(order[:-1])
        # 音乐那一路必须显著像 bed：相关度至少 0.50，而且比第二名高出 0.20。
        if affinity[music] < 0.50 or affinity[music] - affinity[order[-2]] < 0.20:
            return None
        scores = family_scores(
            semantic.probabilities(normalize_level(images[music]), rate)
        )
        # 音乐那一路必须真的像音乐：不能是 singing、不能像 speech 占主导。
        if (
            scores["singing"] >= engine.config.event_threshold
            or scores["speech"] >= 0.45
            or scores["music"]
            < max(engine.config.event_threshold, scores["speech"] + 0.10)
        ):
            return None
        # 两条语音候选都必须和独立 vocal 估计有足够相关，至少 0.18。
        if (
            np.min(
                (images[voices] @ vocals)
                / (norms[voices] * max(np.linalg.norm(vocals), 1e-12))
            )
            < 0.18
        ):
            return None
        filtered, spatial = filter_music_images(
            mix, side, images[[*voices, music]], vocals, bed, rate
        )
        candidates = []
        anchors = []
        for index, audio in zip(voices, filtered[:2], strict=True):
            # 要求原始盲分离输出本身就含有这两个声音；通道滤波不许凭空造出
            # 第二个说话人的证据，不然就成了自己验证自己喵。
            c = engine._analyze_candidate(images[index], MUSIC_PAIR_ORIGIN)
            if c is None:
                return None
            v = _speech_excerpts(engine, c)
            if v is None:
                return None
            anchors.append(v)
            # 全频带 image 分析完还要恢复 turn 边界，再和原始盲输出的身份对一下。
            clean = engine._analyze_candidate(audio, MUSIC_PAIR_ORIGIN)
            if clean is None:
                return None
            clean = _restore_turn_edges(clean, audio, rate, engine.config.fade_ms)
            own = v.mean(axis=0)
            corr = float(clean.embedding @ own / max(1e-12, np.linalg.norm(own)))
            # 身份相关度过不了 match_threshold，就说明滤波把这个人改坏了喵。
            if corr < engine._engine_config.match_threshold:
                return None
            candidates.append(clean)
        # 两个 anchor 必须互为不同的人，而且新 candidate 确实同时出现。
        if not _distinct_voices(
            anchors[0],
            anchors[1],
            engine._engine_config.match_threshold,
            engine.config.extraction_consistency_margin,
        ):
            return None
        if not _simultaneous(candidates[0].audio, candidates[1].audio, rate):
            return None
        engine._assign_known_identities(candidates)
        # 两路被 gallery 认成同一个已知 speaker 的话，这次分离就无效喵。
        if (
            candidates[0].speaker_id
            and candidates[0].speaker_id == candidates[1].speaker_id
        ):
            return None
        return MusicPair(candidates, filtered[2], spatial)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None
