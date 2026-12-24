"""通过减去已有人声的可重复 mask，把一段短对话补成一对完整的轨道喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_pair_identity import match_complement_tracks
from .gallery_rate import _matrix, _probe, rate_masks
from .types import _SpeechCandidate

# 本模块产出的轨道挂的 origin 标签。
_ORIGIN = "sepformer:gallery_complement"
# 波形余弦下限 sqrt(0.5) ≈ 0.707。
_WAVE_FLOOR = np.sqrt(0.5)


def _remainder_pair(
    engine: _DecomposerContext,
    speech: np.ndarray,
    old: _SpeechCandidate,
    masks: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """从 masks 里挑出与 old 最匹配的一条做主轨，用 speech 减掉它得到补轨，返回这一对或 None喵。"""
    waves = _matrix(masks, voice=False)
    scores = (waves @ _matrix([old], voice=False).T)[:, 0]
    i = int(np.argmax(scores))
    # 主轨与 old 的相似度要 >= max(_WAVE_FLOOR, 次高 + margin)。
    if scores[i] < max(
        _WAVE_FLOOR, max(np.delete(scores, i)) + engine._engine_config.match_margin
    ):
        return None
    primary = replace(masks[i], origins=(_ORIGIN,))
    remainder = _analyze_local_track(engine, speech - primary.audio, _ORIGIN)
    if remainder is None:
        return None
    # 两条互补结果可能只是因为共享同一段输入才显得一致，所以要求每个速率下
    # 都得由另一条真正独立的分离通道承载这个声音。
    support = (waves @ _matrix([remainder], voice=False).T)[:, 0]
    if max(np.delete(support, i)) < max(
        _WAVE_FLOOR, support[i] + engine._engine_config.match_margin
    ):
        return None
    return [primary, remainder]


def _name_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    pair: list[_SpeechCandidate],
    other: list[_SpeechCandidate],
) -> bool:
    """给两套分离结果命名并核对身份归属，返回是否通过喵。"""
    cfg = engine._engine_config
    # 分别在波形和 voice 两个维度上，检查 pair 与 other 的对角项是否明显占优。
    for voice, minimum in ((False, _WAVE_FLOOR), (True, cfg.match_threshold)):
        cross = _matrix(pair, voice=voice) @ _matrix(other, voice=voice).T
        if min(np.diag(cross)) < max(
            minimum, max(cross[0, 1], cross[1, 0]) + cfg.match_margin
        ):
            return False
    for estimates in (pair, other):
        engine._assign_known_identities(estimates, snapshot=profiles)
    # 第二条（remainder）必须是可信的明确认领。
    if not _confirmed_claim(engine, profiles, pair, other, 1):
        return False
    # 第一条（anchor）认领不了时允许降级为匿名，但前提是两套结果都有身份模型。
    if not _confirmed_claim(engine, profiles, pair, other, 0):
        first = pair[0]
        if first.identity_model is None or other[0].identity_model is None:
            return False
        first.identity_ambiguous |= (
            first.speaker_id is not None
            or other[0].identity_ambiguous
            or other[0].speaker_id is not None
        )
        first.speaker_id = first.display_name = first.identity_score = None
    return True


def _confirmed_claim(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    pair: list[_SpeechCandidate],
    other: list[_SpeechCandidate],
    index: int,
) -> bool:
    """核对两套估计对 pair[index] 的身份认领是否一致且压得过另一条轨道，返回是否通过喵。"""
    name = pair[index].speaker_id
    if name is None or other[index].speaker_id != name:
        return False
    prototype = next(v for row, v in profiles.profiles if row["id"] == name)
    supported = False
    for estimates in (pair, other):
        # 即使另一条轨道因为次高差距太小没进入正式认领名单，这里也要把它算作对手。
        rival = engine._track_identity_embedding(estimates[1 - index])
        score = estimates[index].identity_score
        if (
            rival is None
            or score is None
            or score - float(prototype @ l2_normalize(rival))
            < engine._identity_config.match_margin
        ):
            return False
        if not supported:
            # 只要有一轮 _probe 给出 supported 的 top==name 投票，就算有支持。
            vote = _probe(engine, profiles, estimates[index])
            supported = vote is not None and vote.top == name and vote.supported
    return supported


def _improves_assignment(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    previous: list[_SpeechCandidate],
    anchor: _SpeechCandidate,
    pair: list[_SpeechCandidate],
) -> bool:
    """检查新分配相比旧轨道是否有实质改善，返回是否可以接受喵。"""
    names = {c.speaker_id for c in pair if c.speaker_id is not None}
    old_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    # 旧的已知身份必须全部保留在新结果里。
    if not old_names <= names:
        return False
    moved = False
    for old in previous:
        if old.speaker_id is None:
            continue
        corr = (_matrix(pair, voice=False) @ _matrix([old], voice=False).T)[:, 0]
        best = int(np.argmax(corr))
        if pair[best].speaker_id == old.speaker_id:
            continue
        # 只允许把一个弱名字从被跟踪的 anchor 挪到已确认的 remainder 上，
        # 而且两轮分离都必须更偏向后者。
        if (
            old is not anchor
            or best != 0
            or old.speaker_id != pair[1].speaker_id
            or pair[0].speaker_id is not None
        ):
            return False
        prior = _probe(engine, profiles, old)
        if prior is None or prior.supported:
            return False
        moved = True
    # 旧轨道不足 2 条、名字集合真的扩大了、或者确实发生了迁移，都算改善。
    return len(previous) < 2 or old_names < names or moved


def recover_gallery_complement(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    native: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """尝试把不完整的一对轨道补全，成功返回 (轨道列表, 残差)，否则 None喵。"""
    # 至少要有 2 条 native mask；previous 只能是 1 条，或 2 条但至少一条匿名。
    if (
        len(native) < 2
        or not 1 <= len(previous) <= 2
        or (len(previous) == 2 and all(c.speaker_id for c in previous))
    ):
        return None
    alternate = None
    best = None
    best_rank = (0, -1.0)
    unresolved = []
    single_anchor_pair = None
    for old in previous:
        pair = _remainder_pair(engine, speech, old, native)
        if pair is None:
            continue
        # 单锚点 + 3 条 native mask 时留个备选，最后走 mask complement 复核。
        if len(previous) == 1 and len(native) == 3:
            single_anchor_pair = pair
        if alternate is None:
            alternate = rate_masks(engine, speech, band, alternate=True)
            if len(alternate) < 2:
                break
        other = _remainder_pair(engine, speech, old, alternate)
        if other is None:
            continue
        # 两条旧轨道时记录未定案的结果，后面可交给 match_complement_tracks 再试。
        if len(previous) == 2:
            unresolved.append((pair, other))
        if not _name_pair(engine, profiles, pair, other):
            continue
        if not _improves_assignment(engine, profiles, previous, old, pair):
            continue
        residual = _checked_residual(engine, speech, previous, pair)
        if residual is None:
            continue
        # 排序依据：先比命名条数，再比 pair 与 other 的波形对齐度最小值。
        rank = (
            sum(c.speaker_id is not None for c in pair),
            min(np.diag(_matrix(pair, voice=False) @ _matrix(other, voice=False).T)),
        )
        if rank > best_rank:
            best_rank = rank
            best = sorted(pair, key=lambda c: c.start), residual
    if best is not None:
        return best
    for pair, other in unresolved:
        matched = match_complement_tracks(engine, profiles, previous, pair, other)
        if matched is not None:
            residual = _checked_residual(engine, speech, previous, matched)
            if residual is not None:
                return sorted(matched, key=lambda c: c.start), residual
    # 兜底：单锚点且注册库至少有 3 人时，请目标提取器来做最终验证。
    if (
        single_anchor_pair is not None
        and engine._extractor is not None
        and len(profiles) >= 3
    ):
        return _verify_mask_complement(
            engine, profiles, speech, previous[0], native, single_anchor_pair
        )
    return None


def _verify_mask_complement(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    old: _SpeechCandidate,
    masks: list[_SpeechCandidate],
    pair: list[_SpeechCandidate],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """请目标提取器来核实藏在旧轨道里的某个注册说话人，成功返回 (轨道对, 残差)喵。"""
    extractor = engine._extractor
    assert extractor is not None
    vote = _probe(engine, profiles, pair[1])
    if vote is None or not vote.supported:
        return None
    # 要拿另一条独立观测到的 mask 来做条件，不能只信提名这个目标的那次减法；
    # 两者必须都支持同一位注册说话人。
    cross = _matrix(pair, voice=False) @ _matrix(masks, voice=False).T
    a, b = np.argmax(cross, axis=1)
    if a == b or cross[1, b] < max(
        _WAVE_FLOOR, max(np.delete(cross[1], b)) + engine._engine_config.match_margin
    ):
        return None
    support = _probe(engine, profiles, masks[b])
    if support is None or not support.supported or support.top != vote.top:
        return None
    extra = masks[next(i for i in range(3) if i not in (a, b))]
    # pair 的两条波形张成基底，多出来的 mask 必须基本能由它俩线性表示。
    basis = np.stack([tr.audio for tr in pair], axis=1)
    gains, *_ = np.linalg.lstsq(basis, extra.audio, rcond=1e-3)
    if np.linalg.norm(extra.audio - basis @ gains) > 0.18 * np.linalg.norm(speech):
        return None
    estimate = extractor.extract(speech, masks[b].audio)
    # 把提取结果按最小二乘缩放回 speech 的增益尺度，只调幅度不改波形方向。
    estimate = estimate * (
        float(speech @ estimate) / max(float(estimate @ estimate), 1e-12)
    )
    checked = []
    origin = "sepformer:gallery_vox_complement"
    # 提取出的目标与 speech 减去目标后的残留，都要重新过一遍本地轨道分析。
    for signal in (speech - estimate, estimate):
        tr = _analyze_local_track(engine, signal, origin)
        if tr is None:
            return None
        checked.append(tr)
    if not _name_pair(engine, profiles, pair, checked) or not _improves_assignment(
        engine, profiles, [old], old, pair
    ):
        return None
    if pair[0].speaker_id is None:
        # 同一位注册说话人的两个短语也可能各自占一条 mask；只要它看起来的
        # 同伴仍然有明确名字，就保留单条轨道。
        for witness in (pair[0], checked[0]):
            claim = _probe(engine, profiles, witness)
            if claim is None or claim.supported:
                return None
    # 如果旧轨道的名字被挪到了别处，而原身份是有自定义阈值的，不能乱迁移。
    relocated = old.speaker_id is not None and pair[0].speaker_id != old.speaker_id
    if relocated and any(
        row["id"] == old.speaker_id
        and (row["threshold"] is not None or row["gallery_threshold"] is not None)
        for row, _ in profiles.profiles
    ):
        return None
    # 多出来的那条 mask 不能被识别成 pair 之外的第三个身份。
    other = _probe(engine, profiles, extra)
    if (
        other is not None
        and other.status is RecognitionStatus.IDENTIFIED
        and other.top not in {tr.speaker_id for tr in pair}
    ):
        return None
    residual = _checked_residual(engine, speech, [old], pair)
    if residual is None:
        return None
    return sorted(
        (replace(tr, origins=(origin, "voxlock:target_verification")) for tr in pair),
        key=lambda tr: tr.start,
    ), residual


def _checked_residual(
    engine: _DecomposerContext,
    speech: np.ndarray,
    previous: list[_SpeechCandidate],
    pair: list[_SpeechCandidate],
) -> np.ndarray | None:
    """计算 speech 减去 pair 后的残差，并检查残差与旧轨道覆盖情况，不合格返回 None喵。"""
    residual = speech - pair[0].audio - pair[1].audio
    if np.linalg.norm(residual) > 0.18 * np.linalg.norm(speech):
        return None
    # 旧的、带门限的碎片在一个音节内增益就可能变化，所以在更短的时间尺度上
    # 检查每条轨道被解释的能量。
    if not all(
        _covers_existing(
            [track],
            pair,
            engine.sample_rate,
            align_to_clips=True,
            gain_window_seconds=0.1 if track.crosstalk_gated_seconds else 0.5,
        )
        for track in previous
    ):
        return None
    return residual
