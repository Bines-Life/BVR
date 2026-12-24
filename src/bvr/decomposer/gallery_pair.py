"""用对手说话人的估计波形，去 gallery 里复核重叠的两个声音喵。

短语音段（不超过一个分离窗口）走这条链路：先用盲分离出 mask，再按
VoxLock / 双采样率 / 锚点人群等分支逐一验证，谁先给出可信结果就用谁。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter

from ..errors import BvrError
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_anchor import recover_anchored_group
from .gallery_complement import recover_gallery_complement
from .gallery_guidance import (
    _analyze_local_track,
    _attribute_residual,
    _covers_existing,
)
from .gallery_rate import (
    PeelState,
    rate_masks,
    recover_rate_crowd,
    recover_rate_pair,
    recover_split_voice,
)
from .types import _SpeechCandidate

# 写进 track.origins 的来源标记
_ORIGIN = "sepformer:gallery_pair"
# 模型推理可能抛的异常种类，捕获后当作该分支“没结果”继续走下一步
_MODEL_ERRORS = (BvrError, OSError, RuntimeError, ValueError, np.linalg.LinAlgError)


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    """返回两段波形的归一化相关系数，分母带下限防止除零。"""
    return float(x @ y) / max(float(np.linalg.norm(x) * np.linalg.norm(y)), 1e-12)


def _confirmed_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    target: _SpeechCandidate,
    rival: _SpeechCandidate,
) -> _SpeechCandidate | None:
    """借对手的估计再算一遍目标波形，确认后再返回带名字的 track。

    先用 gallery 判断这个 mask 像谁；再用 VoxLock 抽出对手并相减得到第二份
    观测，两份都要能认回同一个人，否则返回 None。
    """
    extractor = engine._extractor
    assert extractor is not None
    cfg = engine._identity_config
    vector = engine._track_identity_embedding(target)
    if vector is None:
        return None
    rows = profiles.search(vector, top_k=2)
    decision = decide_match(rows, cfg)
    # 第一名不够分或领先第二名不够，都不值得再花模型算一次
    if rows[0]["score"] < decision.threshold - cfg.match_margin or (
        decision.margin is not None and decision.margin < cfg.match_margin
    ):
        return None
    # VoxLock 按项目采样率估计对手。减掉对手的估计就得到目标的第二份观测，
    # 还顺便带上了 SepFormer 模型带宽以上的频率喵。
    other = extractor.extract(speech, rival.audio)
    origin = "voxlock:rival_verification"
    if _correlation(other, rival.audio) ** 2 >= 0.5:
        gain = float(speech @ other) / max(float(other @ other), 1e-12)
        remainder = speech - gain * other
    elif decision.status is RecognitionStatus.IDENTIFIED:
        # 对手太短时 conditioning 样本质量差，就改为直接估计目标；
        # 目标估计必须同时印证 mask 波形和它原本的名字。
        remainder = extractor.extract(speech, target.audio)
        origin = "voxlock:target_verification"
    else:
        return None
    # 减去对手后的余量必须还和原 mask 高度相关，否则说明减错人了
    if _correlation(remainder, target.audio) < np.sqrt(0.5):
        return None
    check = _analyze_local_track(engine, remainder, _ORIGIN)
    if check is None:
        return None
    engine._assign_known_identities([check], snapshot=profiles)
    if check.speaker_id != rows[0]["speaker_id"]:
        return None
    result: _SpeechCandidate | None
    if decision.status is RecognitionStatus.IDENTIFIED:
        result = target
    else:
        result = _analyze_local_track(engine, 0.5 * (target.audio + remainder), _ORIGIN)
        if result is None:
            return None
    engine._assign_known_identities([result], snapshot=profiles)
    if result.speaker_id != check.speaker_id:
        return None
    result.origins += (origin,)
    return result


def _verify_unresolved_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    mask: _SpeechCandidate,
    remainder: np.ndarray,
    anchor: _SpeechCandidate,
) -> bool:
    """确认 mask 和补回来的余量指向同一个声音，哪怕名字还认不准也可以。"""
    check = _analyze_local_track(engine, remainder, _ORIGIN)
    if check is None:
        return False
    sim, _, margin = engine._target_match(
        check.embedding, mask.embedding, [anchor.embedding]
    )
    cfg = engine._engine_config
    if sim < cfg.match_threshold or margin is None or margin < cfg.match_margin:
        return False
    for probe in (check, mask):
        engine._assign_known_identities([probe], snapshot=profiles)
        if probe.identity_model is None:
            return False
    # 两边不能认成两位不同的已注册说话人
    return mask.speaker_id is None or mask.speaker_id != check.speaker_id


def recover_short_gallery_tracks(
    engine: _DecomposerContext,
    speech: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
    *,
    allow_turn_merges: bool = False,
    allow_dense: bool = True,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """对短语音段尝试所有重叠恢复分支，返回第一个可信结果或 None。

    三个分支按顺序试探：拥挤人群（`recover_rate_crowd` / 锚点组）、两 mask
    对决（VoxLock 或双采样率）、gallery 补全；前一个成功就直接返回喵。
    """
    rate, cfg = engine.sample_rate, engine.config
    separator = engine._blind_separator
    # 只处理时长在两倍最短语音段到一个分离窗口之间的短语音
    if (
        separator is None
        or not len(profiles)
        or not 2 * engine._identity_config.min_speech_seconds * rate
        <= len(speech)
        <= _WINDOWED_SEPARATION_WINDOW_SECONDS * rate
    ):
        return None
    prior_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    limit = cfg.num_speakers if cfg.num_speakers > 0 else cfg.max_speakers
    # 只有未定人数或明确 2 人时才允许走两两配对分支
    pair_allowed = limit >= 2 and cfg.num_speakers in (-1, 2) and len(prior_names) < 2
    try_pair = (
        pair_allowed
        and (len(previous) < 2 or len(profiles) > len(prior_names))
        and (len(previous) <= 2 or allow_turn_merges)
    )
    try_crowd = (
        allow_dense
        and limit > separator.num_sources
        and len(profiles) >= separator.num_sources
        and len(previous) <= separator.num_sources
    )
    try_complement = allow_dense and pair_allowed and 1 <= len(previous) <= 2
    if not (try_pair or try_crowd or try_complement):
        return None
    # 2.2～3.65 kHz 带通信号，交给 mask 校准和上频带分配使用
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    stems = rate_masks(engine, speech, band, alternate=False)
    group_error = None
    if try_crowd and len(stems) == separator.num_sources:
        # previous 有 3 条以上或含匿名项时才记录剥离状态，供锚点组复用
        states: list[PeelState] | None = (
            []
            if len(previous) >= 3 or any(c.speaker_id is None for c in previous)
            else None
        )
        crowd = recover_rate_crowd(
            engine, profiles, speech, stems, previous, band, limit, states=states
        )
        if crowd is not None:
            return crowd
        if states:
            try:
                group = recover_anchored_group(
                    engine, profiles, speech, states, previous, band, limit
                )
            except _MODEL_ERRORS as exc:
                group_error = exc
            else:
                if group is not None:
                    return group
    first = None
    if try_pair and len(stems) == 2:
        first = _recover_two_masks(
            engine, profiles, speech, stems, previous, band, allow_turn_merges
        )
    elif try_pair and allow_dense and len(stems) == 3 and len(previous) == 1:
        first = recover_split_voice(engine, profiles, speech, stems, previous[0], band)
    if try_complement:
        try:
            completed = recover_gallery_complement(
                engine, profiles, speech, stems, first[0] if first else previous, band
            )
        except _MODEL_ERRORS:
            # 已经拿到 first 就吞掉异常，没有的话才把错误抛给上层
            if first is None:
                raise
        else:
            if completed is not None:
                return completed
    # 锚点组分支的模型异常只在这里补抛，别让它把 first 也连累没了
    if first is None and group_error is not None:
        raise group_error
    return first


def _recover_two_masks(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """两个 mask 时的主流程：先 VoxLock 配对，再双采样率复核兜底。"""
    original = None
    vox_error = None
    if engine._extractor is not None:
        try:
            original = _recover_vox_pair(
                engine, profiles, speech, stems, previous, allow_turn_merges
            )
        except _MODEL_ERRORS as exc:
            vox_error = exc
    anchors = original[0] if original else previous
    old_names = {c.speaker_id for c in anchors if c.speaker_id is not None}
    # 锚点里已覆盖 gallery 里最多的名字数时，VoxLock 的结果就够了
    if len(anchors) >= 2 and len(old_names) >= min(2, len(profiles)):
        return original
    minimum = engine._identity_config.min_speech_seconds
    # 两个 stem 都够长，才值得换 5/4 采样率再分离一次互相验证
    if all(c.duration >= minimum for c in stems):
        try:
            extra = recover_rate_pair(
                engine,
                profiles,
                speech,
                stems,
                anchors,
                band,
                allow_turn_merges=allow_turn_merges,
            )
        except _MODEL_ERRORS:
            if original is None:
                raise
        else:
            if extra is not None:
                return extra
    if vox_error is not None:
        raise vox_error
    return original


def _recover_vox_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """VoxLock 配对分支：逐个 mask 用对手证据确认，缺的那半用余量补回来。

    只有存在“已确认的那一条”时才继续；最后要求命名互不重复、残差够小、
    原有语音被覆盖，才返回排好序的 tracks 和残差喵。
    """
    prior_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    min_probe = engine._engine_config.min_speech_seconds
    short = [track.duration < 2 * min_probe for track in stems]
    # 太短的 stem 做不了对手 conditioning，任一条短到连 probe 都不够就退出
    if all(short) or any(track.duration < min_probe for track in stems):
        return None
    for index, track in enumerate(stems):
        if short[index]:
            continue
        views = engine._stem_identity_views(track)
        # 自身双视角的一致性必须先赢过另一条 mask，免得把混叠当成同一个人
        if views is None or (
            float(views[0] @ views[1])
            < float(np.max(views @ stems[1 - index].embedding))
            + engine._engine_config.match_margin
        ):
            return None
    proposed = [
        _confirmed_voice(engine, profiles, speech, track, stems[1 - i])
        for i, track in enumerate(stems)
    ]
    named = {c.speaker_id: c for c in proposed if c is not None}
    if (
        not named
        or not prior_names.issubset(named)
        or (len(previous) >= 2 and prior_names == named.keys())
        or len(named) != sum(c is not None for c in proposed)
    ):
        return None
    tracks = []
    for index, candidate in enumerate(proposed):
        if candidate is None:
            # 另一条已确认的 track 可以当作“要减掉什么”的第二份估计。只要补
            # 集和原 mask 描述的仍是同一个源，就把盲 mask 压掉的语音还原回来。
            anchor = next(iter(named.values()))
            rest = speech - anchor.audio
            if _correlation(rest, stems[index].audio) < np.sqrt(0.5):
                return None
            other = _analyze_local_track(
                engine, 0.5 * (rest + stems[index].audio), _ORIGIN
            )
            if other is None:
                return None
            candidate = _attribute_residual(engine, profiles, other, named)
            if candidate is None or candidate.speaker_id is not None:
                # 归不到名时，至少确认 mask 和余量还是同一个人，再降级成匿名
                if not _verify_unresolved_voice(
                    engine, profiles, stems[index], rest, anchor
                ):
                    return None
                candidate = other
                candidate.speaker_id = candidate.display_name = (
                    candidate.identity_score
                ) = None
                candidate.identity_ambiguous = True
            candidate.origins += tuple(
                tag for tag in anchor.origins if tag.startswith("voxlock:")
            )
        tracks.append(candidate)
    expected = [c.speaker_id for c in tracks]
    withheld = [c.identity_ambiguous for c in tracks]
    engine._assign_known_identities(tracks, snapshot=profiles)
    for track, owner, uncertain in zip(tracks, expected, withheld, strict=True):
        if track.identity_model is None:
            return None
        if uncertain:
            # 之前判定为不确定的，重新赋名后也要压回匿名状态
            track.speaker_id = track.display_name = track.identity_score = None
            track.identity_ambiguous = True
        elif track.speaker_id != owner:
            return None
    residual = speech - tracks[0].audio - tracks[1].audio
    if np.linalg.norm(residual) > 0.42 * np.linalg.norm(speech):
        return None
    if not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=allow_turn_merges
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual
