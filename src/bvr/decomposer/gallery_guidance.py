"""利用已注册的身份来拼装局部盲分离的输出喵。"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy.signal import resample_poly

from ..audio import normalize_level
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..separation import SepFormerSeparator
from ..types import RecognitionStatus
from .audio_ops import _embed_bounded, _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .types import _SpeechCandidate

# 本模块本地分离产出的轨道统一使用这个 origin 标签。
_ORIGIN = "sepformer:gallery_guided"


def corroborate_local_names(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: list[_SpeechCandidate],
) -> int:
    """复核那些曾用来挑选和拼装分离器窗口的名称，返回被撤销命名的轨道数喵。"""
    # 注册库不足 3 人或没有登记样本时，名称可信度没有交叉验证的基础。
    if len(profiles) < 3 or not profiles.enrollments:
        return 0
    rejected = []
    cfg = engine._identity_config
    for track in tracks:
        owner = track.speaker_id
        # 只检查带名字、且完全由本模块（单独一次 gallery_guided 分离）产出的轨道。
        if not owner or track.origins != (_ORIGIN,):
            continue
        vector = engine._track_identity_embedding(track)
        if vector is None:
            continue
        rows = profiles.search(vector, top_k=2)
        top = rows[0]
        # 必须仍是该名字排第一，且没有走自定义阈值或 gallery 阈值。
        if (
            top["speaker_id"] != owner
            or top["threshold"] is not None
            or top["gallery_threshold"] is not None
        ):
            continue
        if profiles.supports_centered(
            vector, owner, cfg.match_threshold, cfg.match_margin
        ):
            continue
        gap = profiles.enrollment_margin(vector, owner)
        # centered 不支持、enrollment margin 也不够，就撤销命名。
        if gap is not None and gap < cfg.match_margin:
            rejected.append(track)
    for track in rejected:
        track.speaker_id = track.display_name = track.identity_score = None
        track.identity_ambiguous = True
    return len(rejected)


def _rank_audio(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    audio: np.ndarray,
    local_reference: np.ndarray | None = None,
) -> list[dict]:
    """对一段音频做身份检索，返回前两名候选（含可能的本地参考）喵。"""
    cfg = engine._identity_config
    piece = normalize_level(
        audio,
        target_rms_dbfs=cfg.target_rms_dbfs,
        peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
    )
    vector = _embed_bounded(
        engine._identity_embedder,
        piece,
        cfg,
        engine.sample_rate,
    )
    ranked = gallery.search(vector, top_k=2)
    if local_reference is not None:
        # 文件本地的说话人会以同一个 mask 和次高差距标准参与竞争；
        # speaker_id 为 None 表示它在本检索之外没有任何注册身份。
        score = float(local_reference @ l2_normalize(vector))
        ranked.append({"speaker_id": None, "score": score})
        ranked.sort(key=lambda row: row["score"], reverse=True)
        return ranked[:2]
    return ranked


def _local_owner(
    engine: _DecomposerContext, gallery: GallerySearchSnapshot, stem: np.ndarray
) -> str | None:
    """在 stem 的开头、中间、结尾各探一次，返回一致确认的注册身份，否则 None喵。"""
    cfg = engine._identity_config
    width = round(cfg.embedding_window_seconds * engine.sample_rate)
    last = max(0, len(stem) - width)
    owner = None
    # 三个采样位置去重后依次探测，任何一个给出不同的明确身份就判为冲突。
    for start in dict.fromkeys((0, last // 2, last)):
        probe = stem[start : start + width]
        if not np.any(probe):
            continue
        ranked = _rank_audio(engine, gallery, probe)
        if decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED:
            speaker = ranked[0]["speaker_id"]
            if owner is not None and speaker != owner:
                return None
            owner = speaker
    return owner


def _covers_existing(
    previous: list[_SpeechCandidate],
    proposed: list[_SpeechCandidate],
    rate: int,
    *,
    align_to_clips: bool = False,
    gain_window_seconds: float = 0.5,
) -> bool:
    """在局部混音增益下保护已有的人声（含匿名轨道），返回每条旧轨道是否都被解释喵。"""
    if not previous:
        return True
    error = np.zeros(len(previous))
    energy = np.zeros(len(previous))
    hop = max(1, round(rate * gain_window_seconds))
    length = len(previous[0].audio)
    # 分窗边界：固定 hop 一组，再加上末尾，后续按相邻边界成对取区间。
    edges = {*range(0, length, hop), length}
    if align_to_clips:
        # 切换片段在边界处会直接归零，即使同一个人在下一切片继续说话；
        # 所以要把每个 clip 的起止点也当作分界，两边各自独立拟合。
        edges.update(
            max(0, min(length, round(t * rate)))
            for c in previous
            for start, end, _ in c.clips
            for t in (start, end)
        )
    for start, end in pairwise(sorted(edges)):
        span = slice(start, end)
        anchors = np.stack([c.audio[span] for c in proposed], axis=1).astype(np.float64)
        observed = np.stack([c.audio[span] for c in previous], axis=1).astype(
            np.float64
        )
        # 每个区间解一次增益，把旧轨道投影到 proposed 张成的空间。
        gain, *_ = np.linalg.lstsq(anchors, observed, rcond=1e-3)
        error += np.sum(np.square(observed - anchors @ gain), axis=0)
        energy += np.sum(np.square(observed), axis=0)
    # 每条旧轨道的总误差都要 <= 25% 的自身能量。
    return bool(np.all(error <= 0.25 * energy))


def _attribute_residual(
    engine: _DecomposerContext,
    gallery: GallerySearchSnapshot,
    candidate: _SpeechCandidate,
    named: dict[str | None, _SpeechCandidate],
) -> _SpeechCandidate | None:
    """检查剩下的语音是否始终属于同一个人，能确定就把 candidate 标上 speaker_id 并返回喵。

    判断不了归属时返回 None。
    """
    rate, cfg = engine.sample_rate, engine._identity_config
    # 把所有 clip 区间拼成一条连续语音，只拿确认是语音的部分做身份判断。
    speech = np.concatenate(
        [
            candidate.audio[round(s * rate) : round(e * rate)]
            for s, e, _ in candidate.clips
        ]
    )
    minimum = round(cfg.min_speech_seconds * rate)
    # 太短（< min_speech_seconds）或太长（> full_context_max_seconds）都不做归因。
    if len(speech) < minimum or len(speech) > round(
        cfg.full_context_max_seconds * rate
    ):
        return None
    pooled = _rank_audio(engine, gallery, speech)
    status = decide_match(pooled, cfg).status
    # 整体判断都模棱两可，直接放弃。
    if status is RecognitionStatus.AMBIGUOUS:
        return None
    owner = pooled[0]["speaker_id"] if status is RecognitionStatus.IDENTIFIED else None
    if len(speech) < 2 * minimum:
        # 短话语没法切出两个独立探测片段，那就用之前已经找到的同名轨道当另一个证据。
        if owner is None or owner not in named:
            return None
        anchor = named[owner]
        rival_embeddings = [
            track.embedding for name, track in named.items() if name != owner
        ]
        similarity, _, margin = engine._target_match(
            candidate.embedding, anchor.embedding, rival_embeddings
        )
        if similarity < engine._engine_config.match_threshold or (
            margin is not None and margin < engine._engine_config.match_margin
        ):
            return None
        anchor_vector = engine._track_identity_embedding(anchor)
        if anchor_vector is None:
            return None
        ranked = gallery.search(anchor_vector, top_k=2)
        # 连锚点自己在注册库里都认不明确，就不能拿它给 candidate 背书。
        if (
            ranked[0]["speaker_id"] != owner
            or decide_match(ranked, cfg).status is not RecognitionStatus.IDENTIFIED
        ):
            return None
        candidate.speaker_id = owner
        return candidate
    if owner is None:
        # 复用盲恢复里的独立 stem 探测：两个视图彼此的相似度必须高于
        # 它们到任何被减去声音的相似度，否则这条残差不能当作匿名个人。
        views = engine._stem_identity_views(candidate)
        if views is None or not named:
            return None
        rivals = np.stack([track.embedding for track in named.values()])
        if (
            float(views[0] @ views[1])
            < float(np.max(views @ rivals.T)) + engine._engine_config.match_margin
        ):
            return None
    # 把语音切成若干块分别投票：匿名要求每块都是 UNKNOWN，已命名要求每块都指向同一人。
    count = max(2, int(np.ceil(len(speech) / (cfg.embedding_window_seconds * rate))))
    confirmed = False
    for part in np.array_split(speech, count):
        ranked = _rank_audio(engine, gallery, part)
        decision = decide_match(ranked, cfg)
        if owner is None:
            if decision.status is not RecognitionStatus.UNKNOWN:
                return None
        elif (
            ranked[0]["speaker_id"] != owner
            or decision.status is RecognitionStatus.AMBIGUOUS
        ):
            return None
        confirmed |= decision.status is RecognitionStatus.IDENTIFIED
    # 已命名的轨道至少要有一块被明确 IDENTIFIED。
    if owner is not None and not confirmed:
        return None
    candidate.speaker_id = owner
    return candidate


def _window_layout(length: int, win: int) -> tuple[list[int], np.ndarray]:
    """规划半窗 hop 的滑动窗口起点，并返回用于重叠相加的 taper 窗喵。"""
    hop = max(1, win // 2)
    starts = list(range(0, length - win + 1, hop))
    # 最后一个窗口贴齐末尾，保证尾巴不会被漏掉。
    if starts[-1] + win < length:
        starts.append(length - win)
    # 正弦平方窗，底部抬到 0.04，避免边缘处权重为零。
    taper = np.maximum(0.04, np.sin(np.pi * (np.arange(win) + 0.5) / win) ** 2).astype(
        np.float32
    )
    return starts, taper


def _fit_stems(
    separator: SepFormerSeparator, chunk: np.ndarray, rcond: float
) -> np.ndarray:
    """把所有分离通道联合拟合到输入的增益与极性上，返回 (通道, 采样) 矩阵喵。"""
    raw = np.stack(separator.separate(chunk), axis=1)
    gains, *_ = np.linalg.lstsq(raw.astype(np.float64), chunk, rcond=rcond)
    return (raw * gains.astype(np.float32)).T


def _local_pieces(
    engine: _DecomposerContext,
    separator: SepFormerSeparator,
    profiles: GallerySearchSnapshot,
    mixture: np.ndarray,
    win: int,
) -> tuple[dict[str, list[tuple[int, np.ndarray]]], np.ndarray]:
    """逐窗分离并把 stem 归属到已识别的 owner，返回各 owner 的片段表和窗口权重喵。"""
    starts, taper = _window_layout(len(mixture), win)
    weights = np.zeros_like(mixture)
    pieces: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for start in starts:
        chunk = mixture[start : start + win]
        weights[start : start + win] += taper
        chunk_norm = np.linalg.norm(chunk)
        # 几乎是静音的窗口跳过，省得白算。
        if chunk_norm <= 1e-8:
            continue
        for stem in _fit_stems(separator, chunk, rcond=1e-5):
            # stem 能量不到本窗输入范数的 4.5%，当作分离噪声丢掉。
            if np.linalg.norm(stem) < 0.045 * chunk_norm:
                continue
            owner = _local_owner(engine, profiles, stem)
            if owner is not None:
                pieces[owner].append((start, stem * taper))

    return pieces, weights


def _analyze_local_track(
    engine: _DecomposerContext, audio: np.ndarray, origin: str = _ORIGIN
) -> _SpeechCandidate | None:
    """把一段已归属的音频分析成 _SpeechCandidate，失败返回 None喵。"""
    rate = engine.sample_rate
    candidate = engine._analyze_candidate(audio, origin)
    if candidate is None:
        return None
    # VAD 边界可能把局部识别 mask 里的词切掉，所以保留所有与已确认语音
    # clip 有交集的、有能量支撑的区间。
    intervals = [
        (start, end)
        for start, end in _frame_activity_intervals(audio, rate)
        if any(start < right and end > left for left, right, _ in candidate.clips)
    ]
    if intervals:
        candidate.audio = _fade_regions(
            audio, rate, intervals, fade_ms=engine.config.fade_ms
        )
        candidate.clips = tuple((s, e, candidate.confidence) for s, e in intervals)
        candidate.embedding = engine._embed_track(candidate.audio, intervals)
    return candidate


def recover_gallery_tracks(
    engine: _DecomposerContext,
    mixture: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """用注册身份引导局部 SepFormer 分离来补充轨道，成功返回 (轨道列表, 残差)喵。"""
    gallery, separator = engine._gallery, engine._blind_separator
    rate = engine.sample_rate
    win = 3 * rate
    # 人数上限：指定了 num_speakers 就严格按它，否则用 max_speakers。
    limit = (
        engine.config.num_speakers
        if engine.config.num_speakers > 0
        else engine.config.max_speakers
    )
    # 需要 gallery 和分离器都在、旧轨道还没满员、且音频比一个窗口长。
    if (
        gallery is None
        or separator is None
        or len(previous) >= limit
        or len(mixture) <= win
    ):
        return None

    # 注册库至少要有 2 人，而且剩余可用人数要多于旧轨道数。
    if len(profiles) < 2 or len(profiles) + 1 <= len(previous):
        return None

    pieces, weights = _local_pieces(engine, separator, profiles, mixture, win)
    if len(pieces) < max(2, len(previous)):
        return None
    unassigned = mixture.copy()
    tracks: dict[str | None, _SpeechCandidate] = {}
    for owner, spans in pieces.items():
        audio = np.zeros_like(mixture)
        # 把属于同一 owner 的各窗口片段按位置叠回去，再除以窗口权重做归一化。
        for start, piece in spans:
            audio[start : start + win] += piece
        audio /= weights
        candidate = _analyze_local_track(engine, audio)
        if candidate is None:
            continue
        unassigned -= audio
        tracks[owner] = candidate
        if len(tracks) > limit:
            return None

    # 降采样到 8 kHz 估算残差能量占比，和 SepFormer 的工作采样率一致。
    source = resample_poly(mixture, 1, 2)
    source_energy = np.dot(source, source)
    rem = resample_poly(unassigned, 1, 2)
    # 归好类的轨道 >= 2 且未被解释的能量 > 3.5% 时，尝试把残差归给某个人。
    if len(tracks) >= 2 and np.dot(rem, rem) > 0.035 * source_energy:
        remainder = engine._analyze_candidate(
            resample_poly(rem, 2, 1)[: len(mixture)], _ORIGIN
        )
        if remainder is not None:
            verified = _attribute_residual(engine, profiles, remainder, tracks)
            if verified is not None:
                residual_id = verified.speaker_id
                if residual_id in tracks:
                    # 残差归属于已有 owner，就把两段音频相加重新分析。
                    merged = engine._analyze_candidate(
                        tracks[residual_id].audio + verified.audio, _ORIGIN
                    )
                    if merged is not None:
                        tracks[residual_id] = merged
                elif len(tracks) < limit:
                    # 否则作为新轨道加入（匿名时 key 为 None）。
                    tracks[residual_id] = verified
    proposed = list(tracks.values())
    # 轨道数必须比旧的多（至少 2 条），且满足指定人数时恰好等于 num_speakers。
    if len(proposed) < max(2, len(previous) + 1) or (
        engine.config.num_speakers > 0 and len(proposed) != engine.config.num_speakers
    ):
        return None
    engine._assign_known_identities(proposed, snapshot=profiles)
    # 每条轨道重新命名后都必须与最初归属一致、不模糊、且带身份模型。
    if any(
        candidate.speaker_id != owner
        or candidate.identity_ambiguous
        or candidate.identity_model is None
        for owner, candidate in tracks.items()
    ):
        return None
    residual = mixture.copy()
    for candidate in proposed:
        residual -= candidate.audio
    # SepFormer 工作在 8 kHz，拿渲染后的轨道与全部 speech 频段输入能量比较，
    # 其中包括数据库里没有的声音。
    rem = resample_poly(residual, 1, 2)
    if np.dot(rem, rem) > 0.20 * source_energy or not _covers_existing(
        previous, proposed, rate
    ):
        return None
    proposed.sort(key=lambda c: c.start)
    return proposed, residual
