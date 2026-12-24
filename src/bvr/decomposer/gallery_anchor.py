"""在把残差通道统一分配之前，先剥掉一条可以重复识别出来的已知声音喵。"""

from __future__ import annotations

import numpy as np

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_rate import PeelState, _matrix, rate_masks
from .types import _SpeechCandidate

# 本模块产出轨道时统一挂上的 origin 标签。
_ORIGIN = "sepformer:gallery_anchor_group"
# 波形余弦下限 sqrt(0.5) ≈ 0.707，低于它就当两条波形没什么关系。
_WAVE_FLOOR = np.sqrt(0.5)


def _dominant(scores: np.ndarray, margin: float) -> int | None:
    """返回 scores 中明显领先的最大值下标；不过下限或领先不足 margin 时返回 None喵。"""
    index = int(np.argmax(scores))
    # 最大值要 >= _WAVE_FLOOR，且领先第二名至少 margin。
    if (
        scores[index] < _WAVE_FLOOR
        or scores[index] - np.max(np.delete(scores, index), initial=-1.0) < margin
    ):
        return None
    return index


def _aligned_masks(
    engine: _DecomposerContext,
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
) -> list[tuple[_SpeechCandidate, _SpeechCandidate]]:
    """把 native 与 alternate 两套 mask 做一一配对，返回配好的候选对列表喵。"""
    if not native or not alternate:
        return []
    # 波形矩阵看「像不像」，voice 矩阵看说话人声纹是否也像。
    wave = _matrix(native, voice=False) @ _matrix(alternate, voice=False).T
    voice = _matrix(native, voice=True) @ _matrix(alternate, voice=True).T
    cfg = engine._engine_config
    pairs = []
    for i, row in enumerate(wave):
        j = _dominant(row, cfg.match_margin)
        # 必须互为最优（双向都选中对方），而且 voice 相似度也达到阈值。
        if (
            j is not None
            and _dominant(wave[:, j], cfg.match_margin) == i
            and voice[i, j] >= cfg.match_threshold
        ):
            pairs.append((native[i], alternate[j]))
    return pairs


def _check_names(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    views: list[tuple[_SpeechCandidate, ...]],
    tracks: list[_SpeechCandidate],
    earlier: dict[str, np.ndarray],
    anchor_owner: str | None,
) -> bool:
    """给所有轨道重新命名，并核对沿用、匿名、锚点及多视图一致性，返回是否通过喵。"""
    engine._assign_known_identities(tracks, snapshot=profiles)
    # 前 anchor 条轨道必须保持之前已经认定的名字，不能漂移。
    if any(t.speaker_id != name for t, name in zip(tracks, earlier)):
        return False
    anchor = len(earlier)
    names = [c.speaker_id for c in tracks]
    # 匿名轨道最多一条；没有锚点身份时锚点之后不能再出现匿名；
    # 有锚点身份时锚点那条必须仍是它；已知名字至少 3 个。
    if (
        names.count(None) > 1
        or (anchor_owner is None and None in names[anchor + 1 :])
        or (anchor_owner is not None and names[anchor] != anchor_owner)
        or len(set(names) - {None}) < 3
    ):
        return False
    cfg = engine._identity_config
    vectors = []
    for group in views:
        group_vectors = []
        for item in group:
            vector = engine._track_identity_embedding(item)
            if vector is None:
                return False
            group_vectors.append(l2_normalize(vector))
        # 把每组向量统一补成 3 行，方便后面和 (3, dim) 的样本对齐。
        vectors.append(
            np.broadcast_to(np.stack(group_vectors), (3, profiles.embedding_dim))
        )
    all_vec = np.stack(vectors)
    owners = {row["id"]: proto for row, proto in profiles.profiles}
    for i, name in enumerate(names):
        samples = all_vec[i]
        if name is None:
            # 匿名说话人的可重复性必须同时高过它最好的已知匹配和与其他轨道的相似度。
            rival = float(np.max(samples @ np.delete(all_vec[:, -1], i, axis=0).T))
            for vec in samples:
                ranked = profiles.search(vec, top_k=2)
                # 如果它其实被明确识别成某个尚未出现在结果里的身份，就说明漏人了。
                if (
                    decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
                    and ranked[0]["speaker_id"] not in names
                ):
                    return False
                rival = max(rival, ranked[0]["score"])
            # 三个视图彼此的相似度要超过 max(阈值, rival + margin)，才敢标为匿名。
            if np.min(samples @ samples.T) < max(
                cfg.match_threshold, rival + cfg.match_margin
            ):
                return False
            tracks[i].identity_ambiguous = True
            continue
        # 三个估计都必须把当前波形排在竞争者前面；既看每个视图的差值符号，也看平均领先量。
        scores = all_vec @ owners[name]
        gap = scores[i] - np.max(np.delete(scores, i, axis=0), axis=0)
        if min(gap) < 0 or np.mean(gap) < cfg.match_margin:
            return False
        if i < anchor:
            continue  # 前面的递归步骤已经检查过两种采样率了。
        centered = False
        for vec in samples:
            ranked = profiles.search(vec, top_k=2)
            decision = decide_match(ranked, cfg)
            if (
                ranked[0]["speaker_id"] != name
                or decision.status is not RecognitionStatus.IDENTIFIED
            ):
                return False
            centered |= profiles.supports_centered(
                vec, name, decision.threshold, cfg.match_margin
            )
        # 没有 centered 支持的话，要求最后一个样本 enrolled margin 达标，
        # 且前两个样本里至少一个也达标。
        if not centered:
            gaps = [profiles.enrollment_margin(vec, name) for vec in samples]
            examples = [gap is not None and gap >= cfg.match_margin for gap in gaps]
            if not examples[-1] or not any(examples[:2]):
                return False
    return True


def _survives_another_removal(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: list[_SpeechCandidate],
    peer_views: list[tuple[_SpeechCandidate, ...]],
    residual: np.ndarray,
    band: np.ndarray,
) -> bool:
    """剥掉匿名轨道里最响的已知同伴后，再核对一次这条匿名轨道是否还站得住喵。"""
    guest = next(track for _, _, track in peer_views if track.speaker_id is None)
    guest_wave = l2_normalize(guest.audio)
    # 找一个已知身份同伴与匿名轨道波形最接近的视图来估算它的贡献。
    native, shifted, _ = max(
        (view for view in peer_views if view[-1].speaker_id is not None),
        key=lambda view: abs(l2_normalize(view[-1].audio) @ guest_wave),
    )
    # 减掉本次 peel 用的声学估计。导出时额外加的 VAD 和淡入淡出可能让同伴
    # 仍有残留，这在意料之中。
    rest = residual - (native.audio + shifted.audio) * 0.5
    cfg = engine._identity_config
    reference = engine._track_identity_embedding(guest)
    if reference is None:
        return False
    reference = l2_normalize(reference)
    names = {c.speaker_id for c in tracks}
    # 两种 alternate 速率掩码各剥一次，结论必须一致。
    for alternate in (False, True):
        estimates = rate_masks(engine, rest, band, alternate=alternate)
        if not estimates:
            return False
        match = _dominant(
            _matrix(estimates, voice=False) @ guest_wave,
            cfg.match_margin,
        )
        if match is None:
            return False
        vector = engine._track_identity_embedding(estimates[match])
        if vector is None:
            return False
        ranked = profiles.search(vector, top_k=2)
        # 如果匿名轨道其实是某个尚未出现的注册身份，就说明归错类了。
        if (
            decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED
            and ranked[0]["speaker_id"] not in names
        ):
            return False
        # 而且它必须仍然更像原来的匿名 guest，而不是别的已知声音。
        if reference @ l2_normalize(vector) < max(
            cfg.match_threshold, ranked[0]["score"] + cfg.match_margin
        ):
            return False
    return True


def _finish_group(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    state: PeelState,
    pairs: list[tuple[_SpeechCandidate, _SpeechCandidate]],
    previous: list[_SpeechCandidate],
    speech: np.ndarray,
    old_anchor: _SpeechCandidate,
    after_anchor: np.ndarray,
    band: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """把剥离后得到的源与新增配对组装成轨道，做全套命名和覆盖校验，通过才返回喵。"""
    tracks = []
    views: list[tuple[_SpeechCandidate, ...]] = []
    for audio in state.sources.values():
        track = _analyze_local_track(engine, audio, _ORIGIN)
        if track is None:
            return None
        tracks.append(track)
        views.append((track,))
    for a, b in pairs:
        # 每对 mask 取平均后作为一条新轨道，并把两个来源都记进该视图。
        track = _analyze_local_track(engine, (a.audio + b.audio) * 0.5, _ORIGIN)
        if track is None:
            return None
        tracks.append(track)
        views.append((a, b, track))
    residual = speech - np.sum([t.audio for t in tracks], axis=0)
    # 残差不能超过 speech 范数的 18%，并且要按 clip 对齐覆盖所有旧轨道。
    if np.linalg.norm(residual) > 0.18 * np.linalg.norm(speech) or not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=True
    ):
        return None
    if not _check_names(
        engine, profiles, views, tracks, state.sources, old_anchor.speaker_id
    ):
        return None
    names = [c.speaker_id for c in tracks]
    waves = _matrix(tracks, voice=False)
    for old in previous:
        if old.speaker_id is None:
            continue
        if old.speaker_id not in names:
            return None
        corr = np.abs(waves @ l2_normalize(old.audio))
        best = _dominant(corr, engine._identity_config.match_margin)
        # 旧轨道的名字必须和波形最接近的新轨道一致；没有明显最优时只允许锚点是匿名。
        if (best is None and old_anchor.speaker_id is not None) or (
            best is not None and names[best] != old.speaker_id
        ):
            return None
    if old_anchor.speaker_id is not None and None in names:
        # 没有旧的匿名轨道来锚定它时，多出来的声音必须超过残差预算，
        # 而且要在独立减除之后仍然存活。
        guest = tracks[names.index(None)]
        if np.linalg.norm(guest.audio) <= 0.18 * np.linalg.norm(speech):
            return None
        if not _survives_another_removal(
            engine,
            profiles,
            tracks,
            views[len(state.sources) + 1 :],
            after_anchor,
            band,
        ):
            return None
    return sorted(tracks, key=lambda c: c.start), residual


def recover_anchored_group(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    states: list[PeelState],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    limit: int,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """在若干剥离状态里找一个能以已知说话人为锚、补全整组的方案，成功返回轨道和残差喵。"""
    margin = engine._engine_config.match_margin
    # 三条已命名的 mask 也可能混着第四个说话人的声音。
    known_roster = len(previous) >= 3 and all(c.speaker_id for c in previous)
    for state in states:
        pairs = _aligned_masks(engine, state.native, state.alternate)
        # 至少得有一对对齐的 mask，且已有源数 + 3 不能超过人数上限。
        if not pairs or len(state.sources) + 3 > limit:
            continue
        native, alternate = (
            _matrix(group, voice=False) for group in (state.native, state.alternate)
        )
        tried: set[int] = set()
        for old in previous:
            # 名单还不可信时，只拿有名字的旧轨道当锚点。
            if old.speaker_id is not None and not known_roster:
                continue
            vector = _matrix([old], voice=False)[0]
            i, j = (
                _dominant(native @ vector, margin),
                _dominant(alternate @ vector, margin),
            )
            if i is None or j is None or i in tried:
                continue
            anchor = (state.native[i], state.alternate[j])
            # 锚点两路必须在前面已经对齐的 pairs 里成对出现。
            if not any(a is anchor[0] and b is anchor[1] for a, b in pairs):
                continue
            tried.add(i)
            # 从残差里减掉锚点，再看剩余 mask 的数量能否组成一个更大的完整组。
            rest = state.residual - (anchor[0].audio + anchor[1].audio) * 0.5
            left = rate_masks(engine, rest, band, alternate=False)
            count = len(state.sources) + 1 + len(left)
            if (
                len(left) < 2
                or count <= max(3, len(previous))
                or count > limit
                or (engine.config.num_speakers > 0 and count != limit)
            ):
                continue
            right = rate_masks(engine, rest, band, alternate=True)
            if len(right) != len(left):
                continue
            aligned = _aligned_masks(engine, left, right)
            # 只有全部剩余 mask 都能配对，并且（名单已可信时）人数刚好 +1，才值得收尾。
            if len(aligned) == len(left) and (
                not known_roster or count == len(previous) + 1
            ):
                result = _finish_group(
                    engine,
                    profiles,
                    state,
                    [anchor, *aligned],
                    previous,
                    speech,
                    old,
                    rest,
                    band,
                )
                if result is not None:
                    return result
    return None
