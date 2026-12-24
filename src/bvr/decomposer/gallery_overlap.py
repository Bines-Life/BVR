"""靠剥离已独立确认的 mask 来救回同时说话的重叠人声喵。

在 gallery 里查身份 + 盲分离出多条 mask，逐层剪枝搜索，确认整段重叠确实
由多个已注册说话人组成时，才把分离结果交给上层。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

from ..audio import normalize_level
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_guidance import (
    _analyze_local_track,
    _attribute_residual,
    _covers_existing,
    _fit_stems,
    _rank_audio,
    _window_layout,
)
from .types import _SpeechCandidate

# 写进 track.origins 的来源标记，方便追溯是哪条链路产出的
_ORIGIN = "sepformer:gallery_recursive"


def _owner(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    audio: np.ndarray,
    local_reference: np.ndarray | None = None,
) -> tuple[str | None, float] | None:
    """给一段音频找主人，返回 (speaker_id, 置信强度) 或 None。

    先切出 VAD 语音段当 probe，两种 probe 都投一次 gallery；两次指向不同
    说话人就直接判无主。语音够长时再把语音切成两半复核，防止半路混进别人。
    """
    cfg = engine._identity_config
    rate = engine.sample_rate
    speech = [
        audio[s.start_sample : s.end_sample]
        for s in engine._segmenter.segments(normalize_level(audio), rate)
    ]
    count = sum(len(part) for part in speech)
    # 语音总长不到最短阈值就别硬认了，宁可漏认也别错认
    minimum = max(1, round(cfg.min_speech_seconds * rate))
    if count < minimum:
        return None
    active = np.concatenate(speech)
    # 语音段没覆盖整段波形时，整段和纯语音各投一次，互相牵制
    probes = (audio, active) if count < len(audio) else (audio,)
    best: tuple[str | None, float] | None = None
    for probe in probes:
        ranked = _rank_audio(engine, profiles, probe, local_reference)
        decision = decide_match(ranked, cfg)
        if decision.status is RecognitionStatus.IDENTIFIED:
            speaker = ranked[0]["speaker_id"]
            # 两种 probe 各认一个主人，说明里面混了人，放弃
            if best is not None and speaker != best[0]:
                return None
            strength = ranked[0]["score"] + (decision.margin or 0.0)
            if best is None or strength > best[1]:
                best = (speaker, strength)
    if best is None:
        return None
    # 语音长度够切成两半时，逐半复核主人是否一致；任一半认成别人就作废
    if count >= 2 * minimum:
        for half in np.array_split(active, 2):
            ranked = _rank_audio(engine, profiles, half, local_reference)
            if (
                ranked[0]["speaker_id"] != best[0]
                and decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
            ):
                return None
    return best


def _speech_band(audio: np.ndarray) -> np.ndarray:
    """把音频降到 SepFormer 吃的 8 kHz 再升回项目时间线，返回同长度的低频带喵。"""
    return resample_poly(resample_poly(audio, 1, 2), 2, 1)[: len(audio)]


def share_upper_band(
    upper: np.ndarray, stems: np.ndarray, band: np.ndarray, rate: int
) -> np.ndarray:
    """按相邻频带的能量占比，把观测到的上频带音频分给各个 mask。

    SepFormer 只输出 4 kHz 以下的成分，4 kHz 以上那截要靠 `band` 频带的功率
    来分配，不然齿音会整段丢掉喵。
    """
    power = np.maximum(
        uniform_filter1d(
            np.square(sosfilt(band, stems, axis=1)), size=round(0.04 * rate), axis=1
        ),
        0.0,
    )
    return (upper * power / np.maximum(power.sum(axis=0), 1e-12)).astype(np.float32)


def _calibrated_masks(
    engine: _DecomposerContext, residual: np.ndarray, band: np.ndarray
) -> np.ndarray:
    """用最小二乘把 residual 拟合成各 mask，并补回 4 kHz 以上的上频带。"""
    separator = engine._blind_separator
    assert separator is not None
    masks = _fit_stems(separator, residual, rcond=1e-4)
    # 模型只吐 4 kHz 以下的频率。拿每个 mask 在相邻频带的实际能量去分
    # 输入的上频带，顺带把这位的齿音也从下一次 probe 里剔掉喵。
    low = _speech_band(residual)
    return masks + share_upper_band(residual - low, masks, band, engine.sample_rate)


@dataclass
class _Assignment:
    """搜索树里的一个状态：已认领的源、剩余残差、累计得分和残差比例。"""

    sources: dict[str | None, np.ndarray]
    residual: np.ndarray
    score: float
    remaining: float


def _solve_window(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    chunk: np.ndarray,
    limit: int,
    band: np.ndarray,
    local_reference: np.ndarray | None = None,
) -> tuple[dict[str | None, np.ndarray], bool]:
    """在单个窗口里做 beam search，返回已认领的源和是否属于拥挤场景。

    每个深度对残差重新拟合 mask 并认主，只有残差降到阈值的方案才会被
    记为 best；拥挤时保留两条 beam 继续往下剥，直到 `limit` 层。
    """
    norm = float(np.linalg.norm(resample_poly(chunk, 1, 2)))
    if norm <= 1e-8:
        return {}, False
    # best_rank 用 (源数量, 平均分 - 残差惩罚) 做字典序比较
    best = _Assignment({}, chunk, 0.0, 1.0)
    best_rank = (0, 0.0)
    beam = [best]
    crowded = False
    for depth in range(limit):
        children = []
        for state in beam:
            masks = _calibrated_masks(engine, state.residual, band)
            levels = np.linalg.norm(masks, axis=1)
            # 能量低于整段 0.075*sqrt(2) 的 mask 当作没开嗓，直接跳过
            active = levels > 0.075 * norm * np.sqrt(2.0)
            labels = [
                _owner(engine, profiles, mask, local_reference) if keep else None
                for mask, keep in zip(masks, active, strict=True)
            ]
            # 第 0 层全部分支都活跃且至少认出两个不同名字，才视为拥挤场景
            if depth == 0:
                crowded = bool(
                    np.all(active) and len({q[0] for q in labels if q is not None}) >= 2
                )
            dominant = int(np.argmax(levels))
            # 深层的最大 mask 若占了残差 86% 以上却没认主，退一步对整段残差认主
            if (
                depth
                and labels[dominant] is None
                and levels[dominant] > 0.86 * np.linalg.norm(state.residual)
            ):
                labels[dominant] = _owner(
                    engine, profiles, state.residual, local_reference
                )
            options = [
                (q[0], mask, q[1])
                for q, mask in zip(labels, masks, strict=True)
                if q is not None and q[0] not in state.sources
            ]
            groups = [[item] for item in options]
            # 名字互不相同的多个 mask 可以一次性一起认领，算一个联合分支
            if len(options) > 1 and len({name for name, _, _ in options}) == len(
                options
            ):
                groups.append(options)
            for group in groups:
                proposed = dict(state.sources)
                proposed.update((name, mask) for name, mask, _ in group)
                if len(proposed) > limit:
                    continue
                residual = state.residual - sum(mask for _, mask, _ in group)
                remaining = float(np.linalg.norm(resample_poly(residual, 1, 2))) / norm
                # 剥完几乎没变小，说明这组 mask 不可信，别浪费深度
                if remaining >= 0.99 * state.remaining:
                    continue
                score = state.score + sum(value for _, _, value in group)
                proposal = _Assignment(proposed, residual, score, remaining)
                rank = (len(proposed), score / len(proposed) - 0.4 * remaining)
                # 残差压到 0.42 以下才算“解释得清”，才能竞争 best
                if remaining <= 0.42 and rank > best_rank:
                    best, best_rank = proposal, rank
                if (
                    crowded
                    and len(group) == 1
                    and remaining > 0.13
                    and len(proposed) < limit
                ):
                    children.append(proposal)
        # 两种剥离顺序可能得到同一份名单。只保留得分更高的那条，
        # 每一层最多留两个不同的名单喵。
        seen: set[frozenset[str | None]] = set()
        beam = []
        for item in sorted(
            children, key=lambda c: c.score - 0.4 * c.remaining, reverse=True
        ):
            roster = frozenset(item.sources)
            if roster not in seen:
                seen.add(roster)
                beam.append(item)
            if len(beam) == 2:
                break
        if not beam:
            break
    return best.sources, crowded


def _narrow_embedding(
    engine: _DecomposerContext, track: _SpeechCandidate
) -> np.ndarray | None:
    """把 track 降到 8 kHz 窄带后再算一次身份 embedding，算不出返回 None。"""
    narrow = _speech_band(track.audio)
    probe = replace(track, audio=narrow)
    cfg = engine._identity_config
    # 只有走老式 raw context 路径时才需要重算 clip embedding，其余复用原向量
    if engine._identity_embedder is engine._embedder and (
        not cfg.use_full_context_embedding or cfg.legacy_raw_context
    ):
        probe.embedding = engine._embed_track(
            narrow, [(a, b) for a, b, _ in track.clips]
        )
    return engine._track_identity_embedding(probe)


def _verify_claims(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: dict[str | None, _SpeechCandidate],
) -> bool:
    """复核渲染后的语音和 SepFormer 真正估计的频带是否对得上。

    逐条检查认领是否站得住；只有唯一一条不确定、且没有匿名 track 时，
    才允许用双视角一致性把它降级成匿名，其余情况一律 False。
    """
    proposed = list(tracks.values())
    engine._assign_known_identities(proposed, snapshot=profiles)
    uncertain = []
    for owner, track in tracks.items():
        if track.identity_model is None:
            return False
        if owner is None:
            # 匿名 track 不许偷偷带着人名，也不许标成 identity_ambiguous
            if track.speaker_id is not None or track.identity_ambiguous:
                return False
            continue
        if track.speaker_id == owner:
            cfg = engine._identity_config
            vector = _narrow_embedding(engine, track)
            if vector is not None:
                ranked = profiles.search(vector, top_k=2)
                if (
                    ranked[0]["speaker_id"] == owner
                    and decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
                ):
                    continue
        uncertain.append(track)
    if not uncertain:
        return True
    # 降级只允许发生在唯一的不确定项上，而且不能有匿名项兜底
    if len(uncertain) != 1 or None in tracks:
        return False
    track = uncertain[0]
    views = engine._stem_identity_views(track)
    if views is None:
        return False
    rivals = np.stack([other.embedding for other in proposed if other is not track])
    # 两个视角的自相似必须明显赢过最强对手，否则宁可整锅退回
    if (
        float(views[0] @ views[1])
        < float(np.max(views @ rivals.T)) + engine._engine_config.match_margin
    ):
        return False
    track.speaker_id = track.display_name = None
    track.identity_score = None
    track.identity_ambiguous = True
    return True


@dataclass
class _LocalReference:
    """上一轮里唯一的匿名 track 及其归一化 embedding，当本地参照物用喵。"""

    track: _SpeechCandidate
    embedding: np.ndarray


def _local_reference(
    engine: _DecomposerContext, previous: list[_SpeechCandidate]
) -> _LocalReference | None:
    """从上一轮结果里挑出唯一的匿名 track 当参照，不满足条件返回 None。

    要求 previous 至少两条、其中恰好一条匿名、且这条有 identity_model 和
    双视角证据，否则没法拿来做局部比对。
    """
    anonymous = [track for track in previous if track.speaker_id is None]
    if len(anonymous) != 1 or len(previous) < 2:
        return None
    anchor = anonymous[0]
    if anchor.identity_model is None or engine._stem_identity_views(anchor) is None:
        return None
    vector = engine._track_identity_embedding(anchor)
    return _LocalReference(anchor, l2_normalize(vector)) if vector is not None else None


def _confirm_local_track(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    reference: _LocalReference,
    track: _SpeechCandidate,
    named: dict[str | None, _SpeechCandidate],
) -> bool:
    """用上一轮匿名参照确认新 track 还是同一个人，是则原地改成匿名并返回 True。

    先比波形相关，再比两种 embedding，确认它既像参照物又不属于已命名的人。
    """
    # 只在较早那条 track 的语音区间上比较。更干净的估计本来就可能延伸出
    # 保守的 VAD 或 turn 边界，别拿这个当反证喵。
    spans = [
        (round(s * engine.sample_rate), round(e * engine.sample_rate))
        for s, e, _ in reference.track.clips
    ]

    def samples(audio: np.ndarray) -> np.ndarray:
        """按参照 track 的语音区间把波形拼成一维，方便算相关。"""
        return np.concatenate([audio[a:b] for a, b in spans])

    old = samples(reference.track.audio)
    old_norm = max(float(np.linalg.norm(old)), 1e-9)

    def correlation(other: _SpeechCandidate) -> float:
        """返回 other 与参照波形在语音区间上的绝对值归一化相关。"""
        y = samples(other.audio)
        return abs(float(old @ y)) / (old_norm * max(float(np.linalg.norm(y)), 1e-9))

    cfg = engine._identity_config
    same = correlation(track)
    # 相关低于 sqrt(0.5)，或者没比已命名的任何一条更像，就不算同一个人
    if (
        same**2 < 0.5
        or same < max(correlation(c) for c in named.values()) + cfg.match_margin
    ):
        return False
    if engine._stem_identity_views(track) is None:
        return False
    ambiguous = False
    # 全频带和 8 kHz 窄带各验一次，任一不过就否决
    for vector in (
        engine._track_identity_embedding(track),
        _narrow_embedding(engine, track),
    ):
        if vector is None:
            return False
        ranked = profiles.search(vector, top_k=2)
        similarity = float(reference.embedding @ l2_normalize(vector))
        if similarity < max(cfg.match_threshold, ranked[0]["score"] + cfg.match_margin):
            return False
        status = decide_match(ranked, cfg).status
        # 认成了没在场的人，说明它不是我们要找的那位匿名角色
        if (
            status is RecognitionStatus.IDENTIFIED
            and ranked[0]["speaker_id"] not in named
        ):
            return False
        ambiguous |= status is not RecognitionStatus.UNKNOWN
    track.speaker_id = track.display_name = None
    track.identity_score = None
    track.origins += ("gallery:local_reference",)
    track.identity_model = cfg.embedding_model
    track.identity_ambiguous = ambiguous
    return True


def recover_overlapping_tracks(
    engine: _DecomposerContext,
    mixture: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """入口：尝试救回重叠人声，成功返回 (新 track 列表, 残差)，否则 None。

    先做一次不带参照物的搜索；没结果且还有名额时，再拿上一轮唯一的匿名
    track 当局部参照重试一次喵。
    """
    gallery, separator = engine._gallery, engine._blind_separator
    limit = (
        engine.config.num_speakers
        if engine.config.num_speakers > 0
        else engine.config.max_speakers
    )
    # 至少要能比盲分离器多分出一个人，且时长够两个最短语音段才值得试
    if (
        gallery is None
        or separator is None
        or limit <= separator.num_sources
        or len(mixture)
        < 2 * round(engine._identity_config.min_speech_seconds * engine.sample_rate)
    ):
        return None
    if len(profiles) < separator.num_sources:
        return None
    proposal = _recover_windows(engine, mixture, previous, profiles, limit, None)
    if proposal is not None or len(previous) >= limit:
        return proposal
    reference = _local_reference(engine, previous)
    if reference is None:
        return None
    return _recover_windows(engine, mixture, previous, profiles, limit, reference)


def _recover_windows(
    engine: _DecomposerContext,
    mixture: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
    limit: int,
    reference: _LocalReference | None,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """在重叠窗口上逐个解 `_solve_window`，再拼接、补残差并做全套复核。

    所有窗口的 mask 用 taper 窗加权拼回整段，减掉后剩下的残差若还够响，
    就再当匿名/已命名候选补一次；最后检查覆盖、残差比例和命名一致性。
    """
    separator = engine._blind_separator
    assert separator is not None
    rate = engine.sample_rate
    width = min(round(_WINDOWED_SEPARATION_WINDOW_SECONDS * rate), len(mixture))
    starts, taper = _window_layout(len(mixture), width)
    # 2.2～3.65 kHz 的带通只看齿音/高频能量，用来给 mask 分配上频带
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    weights = np.zeros_like(mixture)
    parts: dict[str | None, list[tuple[int, np.ndarray]]] = {}
    crowded = False
    for start in starts:
        chunk = mixture[start : start + width]
        found, saturated = _solve_window(
            engine,
            profiles,
            chunk,
            limit,
            band,
            reference.embedding if reference is not None else None,
        )
        crowded |= saturated
        weights[start : start + width] += taper
        for name, mask in found.items():
            parts.setdefault(name, []).append((start, mask * taper))
    # 只有确认是拥挤场景、且分出的源数足够多才继续，否则直接放弃
    if not crowded or len(parts) < max(separator.num_sources, len(previous) - 1):
        return None
    tracks: dict[str | None, _SpeechCandidate] = {}
    residual = mixture.copy()
    for name, pieces in parts.items():
        audio = np.zeros_like(mixture)
        for start, piece in pieces:
            audio[start : start + width] += piece
        # taper 加权后要除回去，得到无窗失真的整段波形
        candidate = _analyze_local_track(engine, audio / weights, _ORIGIN)
        if candidate is None:
            continue
        tracks[name] = candidate
        residual -= candidate.audio
        if len(tracks) > limit:
            return None
    # 带本地参照的模式必须保留一个匿名槽位，否则参照就没意义了
    if reference is not None and None not in tracks:
        return None
    mixture_norm = np.linalg.norm(resample_poly(mixture, 1, 2))
    rem = resample_poly(residual, 1, 2)
    # 残差仍超过 8 kHz 域混合能量的 18% 时，试着单独把它归给某个 gallery 人
    if len(tracks) < limit and np.linalg.norm(rem) > 0.18 * mixture_norm:
        remainder = engine._analyze_candidate(
            resample_poly(rem, 2, 1)[: len(mixture)], _ORIGIN
        )
        if remainder is not None:
            verified = _attribute_residual(engine, profiles, remainder, tracks)
            if verified is not None and verified.speaker_id not in tracks:
                tracks[verified.speaker_id] = verified
                residual -= verified.audio
    if len(tracks) < max(separator.num_sources + 1, len(previous)) or (
        engine.config.num_speakers > 0 and len(tracks) != limit
    ):
        return None
    proposed = list(tracks.values())
    if reference is None:
        if not _verify_claims(engine, profiles, tracks):
            return None
    else:
        named: dict[str | None, _SpeechCandidate] = {
            k: v for k, v in tracks.items() if k is not None
        }
        # 带参照时新结果必须比上一轮更多，且已命名部分要全部过验
        if len(proposed) <= len(previous) or not _verify_claims(
            engine, profiles, named
        ):
            return None
        # 上一轮已命名的人不能在新名单里消失
        if any(
            old.speaker_id is not None and old.speaker_id not in named
            for old in previous
        ):
            return None
        if any(c.speaker_id != k for k, c in named.items()) or not _confirm_local_track(
            engine, profiles, reference, tracks[None], named
        ):
            return None
    error = np.linalg.norm(resample_poly(residual, 1, 2))
    # 残差误差超过 42%，或原有语音没被新结果覆盖，都不算成功
    if error > 0.42 * mixture_norm or not _covers_existing(previous, proposed, rate):
        return None
    # 源数量和上一轮一样时，残差必须明显小于上一轮留下的残差才算有进步
    if len(proposed) == len(previous):
        previous_residual = mixture.copy()
        for old in previous:
            previous_residual -= old.audio
        if error > 0.85 * np.linalg.norm(resample_poly(previous_residual, 1, 2)):
            return None
    proposed.sort(key=lambda c: c.start)
    return proposed, residual
