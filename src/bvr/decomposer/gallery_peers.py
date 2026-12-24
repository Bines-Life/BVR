"""把剩下的一个 gallery 名字放到每个已知同伴旁边分离，逐一验证喵。

只有唯一匿名 track、其余都已命名时才走这里；同一段混合音频在不同同伴
陪衬下重复验证，结果一致才给那个匿名者署名。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import butter

from ..config import EngineConfig
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_native import _alignment, _set_name
from .gallery_rate import _Match, _matrix, _probe, rate_masks
from .types import _SpeechCandidate


@dataclass(frozen=True)
class _Witness:
    """一次混合条件下的见证：目标认领结果、是否单独验证过、剩余通道数喵。"""

    target: _Match
    individually_verified: bool
    unassigned_channels: int


def _witness(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    audio: np.ndarray,
    band: np.ndarray,
    waves: np.ndarray,
    expected: list[tuple[int, str, np.ndarray]],
) -> _Witness | None:
    """用两种采样率相位分离一次，检查每个 expected 是否都找到了对得上的 mask。

    `expected` 每项是 (波形下标, 期望名字, 参考 embedding)。任一项对不上就
    换另一种相位重来；只能退而求其次时返回 fallback 见证，全失败返回 None。
    """
    cfg = engine._identity_config
    fallback = None
    for shifted in (False, True):
        masks = rate_masks(engine, audio, band, alternate=shifted)
        if len(masks) < len(expected) or len(masks) < 2:
            continue
        correlations = waves @ _matrix(masks, voice=False).T
        votes: list[_Match] = []
        individually_verified = True
        for i, owner, reference in expected:
            j = int(correlations[i].argmax())
            # mask j 必须明显更像第 i 条波形，且领先其它 mask 足够多
            if not _alignment(correlations, i, j, np.sqrt(0.5), cfg.match_margin):
                break
            vote = _probe(engine, gallery, masks[j])
            if (
                vote is None
                or vote.top != owner
                or vote.status
                not in (RecognitionStatus.IDENTIFIED, RecognitionStatus.AMBIGUOUS)
                or float(l2_normalize(vote.vector) @ reference) < cfg.match_threshold
            ):
                break
            margin = gallery.enrollment_margin(vote.vector, owner)
            if margin is None:
                break
            if (
                vote.status is not RecognitionStatus.IDENTIFIED
                or margin < cfg.match_margin
            ):
                # 只有配对混合里的第一条（目标）通道能跨多次运行取得印证，
                # 它已命名的同伴必须自己单独过关喵。
                if votes or len(expected) == 1:
                    break
                individually_verified = False
            votes.append(vote)
        else:
            witness = _Witness(
                votes[0], individually_verified, len(masks) - len(expected)
            )
            if individually_verified:
                return witness
            if fallback is None:
                fallback = witness
    return fallback


def _consistent_without_each_witness(
    gallery: GallerySearchSnapshot, config: EngineConfig, votes: list[_Match]
) -> bool:
    """去掉任意一份见证后，剩下的视角仍要能确认目标主人喵。"""
    owner = votes[0].top
    vectors = np.stack([l2_normalize(vote.vector) for vote in votes])
    total = vectors.sum(axis=0, dtype=np.float64)
    for vector in vectors:
        other_views = total - vector
        # 只剩一份视角时没有“去掉它”的余量可言，直接不通过
        if np.linalg.norm(other_views) <= 1e-12:
            return False
        query = l2_normalize(other_views)
        ranked = gallery.search(query, top_k=2)
        decision = decide_match(ranked, config)
        if (
            ranked[0]["speaker_id"] != owner
            or decision.status is not RecognitionStatus.IDENTIFIED
        ):
            return False
        gap = gallery.enrollment_margin(query, owner)
        if (
            gap is None
            or gap < config.match_margin
            or not gallery.supports_centered(
                query, owner, decision.threshold, config.match_margin
            )
        ):
            return False
    return True


def confirm_remaining_identity(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    mixture: np.ndarray,
    tracks: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """给剩下唯一的匿名 track 认名，成功返回替换后的列表，否则 None。

    条件很苛刻：恰好一个匿名、至少两个不同已命名同伴、gallery 里还有别的
    候选、混合长度不超过一个分离窗口。接着把每个同伴轮流放回混合里，逐个
    做见证，最后汇总成 peer_verified 或 peer_consensus 来源喵。
    """
    anonymous = [i for i, tr in enumerate(tracks) if tr.speaker_id is None]
    names = {tr.speaker_id for tr in tracks if tr.speaker_id is not None}
    rate = engine.sample_rate
    # 同伴名字必须两两不同且都在场；gallery 里要留有比现有名字更多的候选
    if (
        len(anonymous) != 1
        or len(names) < 2
        or len(names) != len(tracks) - 1
        or len(gallery) <= len(names)
        or not gallery.enrollments
        or len(mixture) > round(_WINDOWED_SEPARATION_WINDOW_SECONDS * rate)
    ):
        return None
    i = anonymous[0]
    track = tracks[i]
    raw = _probe(engine, gallery, track)
    # 匿名者第一眼必须指向一个不在场的新名字
    if raw is None or raw.top in names:
        return None
    remaining = mixture.copy()
    peers = []
    for j, peer in enumerate(tracks):
        if peer.speaker_id is None:
            continue
        known = _probe(engine, gallery, peer)
        # 每个已命名同伴都要能被自己证实，才配当见证者
        if (
            known is None
            or known.top != peer.speaker_id
            or known.status is not RecognitionStatus.IDENTIFIED
        ):
            return None
        remaining -= peer.audio
        peers.append((j, known.top, l2_normalize(known.vector)))
    if raw.status is not RecognitionStatus.IDENTIFIED:
        # 一次没认出来，就把去掉同伴后的补集音频再当成 track 投一次
        intervals = [(a, b) for a, b, _ in track.clips]
        complement = replace(
            track, audio=remaining, embedding=engine._embed_track(remaining, intervals)
        )
        vote = _probe(engine, gallery, complement)
        if (
            vote is None
            or vote.top != raw.top
            or vote.status is not RecognitionStatus.IDENTIFIED
        ):
            return None
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    waves = _matrix(tracks, voice=False)
    target = (i, raw.top, l2_normalize(raw.vector))
    original = _witness(engine, gallery, mixture, band, waves, [target])
    if original is None:
        return None
    witnesses = [original]
    # 换一个同伴陪衬会改变 separator 的输入。每次都必须还回两条不同且
    # 各自对得上的波形，包括被换上去的那个同伴喵。
    for peer_evidence in peers:
        paired = remaining + tracks[peer_evidence[0]].audio
        check = _witness(engine, gallery, paired, band, waves, [target, peer_evidence])
        if check is None:
            return None
        witnesses.append(check)
    votes = [w.target for w in witnesses]
    if not any(vote.supported for vote in votes):
        return None
    origin = "gallery:peer_verified"
    if not all(w.individually_verified for w in witnesses):
        # 多出来的活跃通道和“二人混合”的解释矛盾，简单平均可能藏住
        # 还没解决的第三个声音，所以这里不能糊弄过去。
        if any(w.unassigned_channels for w in witnesses[1:]):
            return None
        if not _consistent_without_each_witness(
            gallery, engine._identity_config, votes
        ):
            return None
        origin = "gallery:peer_consensus"
    result = tracks.copy()
    named = _set_name(track, original.target, engine._identity_config.embedding_model)
    result[i] = replace(named, origins=(*named.origins, origin))
    return result
