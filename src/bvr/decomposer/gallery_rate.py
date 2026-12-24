"""用两种输入采样率交叉核对短语音 mask 和它们对应的 gallery 命名喵。

同一段短语音分别以原采样率和 5/4 倍采样率喂给分离器，两次得到的 mask
必须一一对得上、名字也一致，才敢把名字写进结果。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from scipy.signal import resample_poly

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_overlap import _calibrated_masks
from .types import _SpeechCandidate

# `alternate=True`（5/4 采样率）那条链路写进 origins 的来源标记
_ORIGIN = "sepformer:gallery_rate_pair"


def rate_masks(
    engine: _DecomposerContext, speech: np.ndarray, band: np.ndarray, *, alternate: bool
) -> list[_SpeechCandidate]:
    """按指定采样率分离一次 speech，返回能量够格的 mask 列表。

    `alternate=True` 时先把输入升到 5/4 倍采样率再分离，结果再降回原长度，
    相当于换个“视角”看同一段语音喵。
    """
    model_input = resample_poly(speech, 5, 4) if alternate else speech
    masks = _calibrated_masks(engine, model_input, band)
    if alternate:
        masks = resample_poly(masks, 4, 5, axis=1)[:, : len(speech)]
    # 低于整段 7.5% 能量的 mask 当作噪声，不进入候选
    level = 0.075 * np.linalg.norm(speech)
    tracks = []
    for mask in masks:
        if np.linalg.norm(mask) > level:
            c = _analyze_local_track(
                engine, mask, _ORIGIN if alternate else "sepformer:gallery_pair"
            )
            if c is not None:
                tracks.append(c)
    return tracks


def _matrix(tracks: list[_SpeechCandidate], *, voice: bool) -> np.ndarray:
    """把一组 track 的波形或 embedding 堆成按行 L2 归一化的矩阵。"""
    rows = np.stack([c.embedding if voice else c.audio for c in tracks])
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class _Match:
    """一次 gallery probe 的结果：第一名、判决状态、是否被中心化支持等喵。"""

    top: str
    status: RecognitionStatus
    supported: bool
    vector: np.ndarray
    score: float
    display_name: str


def _probe(
    engine: _DecomposerContext, profiles: GallerySearchSnapshot, track: _SpeechCandidate
) -> _Match | None:
    """给 track 算身份向量并查 gallery，取不到向量返回 None。"""
    vector = engine._track_identity_embedding(track)
    if vector is None:
        return None
    cfg = engine._identity_config
    ranked = profiles.search(vector, top_k=2)
    decision = decide_match(ranked, cfg)
    owner = ranked[0]["speaker_id"]
    # supported 表示这次认领不仅有 IDENTIFIED，还通过了 centered 检验
    supported = (
        decision.status is RecognitionStatus.IDENTIFIED
        and profiles.supports_centered(
            vector, owner, decision.threshold, cfg.match_margin
        )
    )
    return _Match(
        owner,
        decision.status,
        supported,
        vector,
        ranked[0]["score"],
        ranked[0]["display_name"],
    )


def recover_rate_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    *,
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """换 5/4 采样率再分离一次，掩码数仍是 2 时交给 `_verified_pair` 对账。"""
    alternative = rate_masks(engine, speech, band, alternate=True)
    if len(alternative) != 2:
        return None
    return _verified_pair(
        engine,
        profiles,
        speech,
        stems,
        alternative,
        previous,
        allow_turn_merges,
    )


def _verified_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    alternative: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """对齐两套 mask 并复核命名，成功返回排好序的 tracks 和残差。

    先按波形相关把 stems 和 alternative 配对；每对在波形和 embedding 两个
    层面上都要分得开、名字一致且有 supported 证据，否则那条降为匿名喵。
    """
    wave = _matrix(stems, voice=False) @ _matrix(alternative, voice=False).T
    order = np.argmax(wave, axis=1)
    # 两条 stem 不能抢同一个 alternative mask
    if order[0] == order[1]:
        return None
    alternative = [alternative[i] for i in order]
    margin = engine._engine_config.match_margin
    # 波形相关下限 sqrt(0.5)，embedding 下限用配置的 match_threshold
    for scores, minimum in (
        (wave[:, order], np.sqrt(0.5)),
        (
            _matrix(stems, voice=True) @ _matrix(alternative, voice=True).T,
            engine._engine_config.match_threshold,
        ),
    ):
        same = np.diag(scores)
        if min(same) < minimum or min(same) - max(scores[0, 1], scores[1, 0]) < margin:
            return None
    tracks = [replace(c, origins=(_ORIGIN,)) for c in stems]
    engine._assign_known_identities(tracks, snapshot=profiles)
    probes = []
    for track, other in zip(tracks, alternative, strict=True):
        first = _probe(engine, profiles, track)
        second = _probe(engine, profiles, other)
        if first is None or second is None or track.identity_model is None:
            return None
        probes.append((first, second))
        # 两个采样率都认回原名字、都是 IDENTIFIED，且至少一边有 centered 支持
        if (
            first.top == second.top == track.speaker_id
            and first.status is second.status is RecognitionStatus.IDENTIFIED
            and (first.supported or second.supported)
        ):
            continue
        track.speaker_id = track.display_name = None
        track.identity_score = None
        track.identity_ambiguous = any(
            p.status is not RecognitionStatus.UNKNOWN for p in (first, second)
        )
    names = {c.speaker_id for c in tracks if c.speaker_id is not None}
    old_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    # 必须有新名字；上一轮已有 2 人以上时，名字集合还得严格变大
    if not names or (len(previous) >= 2 and not old_names < names):
        return None
    if old_names - names:
        # 只有当旧认领的波形在两套估计里都跟着那个独立的匿名说话人时，
        # 才允许撤掉这一个孤立的旧认领喵。
        if len(previous) != 1 or len(names) != 1 or len(profiles) <= 2:
            return None
        source = previous[0]
        prior = _probe(engine, profiles, source)
        if prior is None or (prior.top == source.speaker_id and prior.supported):
            return None
        unknown = next(i for i, c in enumerate(tracks) if c.speaker_id is None)
        if any(p.top == source.speaker_id for p in probes[unknown]):
            return None
        for estimates in (stems, alternative):
            corr = (_matrix([source], voice=False) @ _matrix(estimates, voice=False).T)[
                0
            ]
            if corr[unknown] < max(np.sqrt(0.5), corr[1 - unknown] + margin):
                return None
    residual = speech - tracks[0].audio - tracks[1].audio
    if np.linalg.norm(residual) > 0.42 * np.linalg.norm(speech) or not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=allow_turn_merges
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual


def recover_split_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    old: _SpeechCandidate,
    band: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """两个 mask 疑似同属一个已注册声音时，把第二个人从里面拆出来喵。

    3 个 mask 里有两个指向同一主人时，把这两条合回一条并当成目标，再用
    另一个采样率单独解释一遍，确认后才重组结果。
    """
    claims: dict[str, list[int]] = {}
    for i, stem in enumerate(stems):
        match = _probe(engine, profiles, stem)
        if match is not None and match.status is RecognitionStatus.IDENTIFIED:
            claims.setdefault(match.top, []).append(i)
    for owner, indices in claims.items():
        if len(indices) == 2:
            break
    else:
        return None
    # 撞名的如果就是旧认领本人，那不是“拆错”，是本来就这样
    if owner == old.speaker_id:
        return None
    left, right = indices
    survivor = next(i for i in range(3) if i not in indices)
    cfg = engine._engine_config
    voices = _matrix(stems, voice=True)
    # 两条撞名 mask 的相似度要够高，且明显高过它们和幸存者的相似度
    if voices[left] @ voices[right] < max(
        cfg.match_threshold, max(voices[indices] @ voices[survivor]) + cfg.match_margin
    ):
        return None
    combined = _analyze_local_track(
        engine, stems[left].audio + stems[right].audio, _ORIGIN
    )
    if combined is None:
        return None
    pair = [stems[survivor], combined]
    waves = _matrix(pair, voice=False)
    # 旧 track 的波形要明显对应幸存者，而不是合回来的那对
    prior = (waves @ _matrix([old], voice=False).T)[:, 0]
    if prior[0] < max(np.sqrt(0.5), prior[1] + cfg.match_margin):
        return None
    alternate = rate_masks(engine, speech, band, alternate=True)
    if len(alternate) < 2:
        return None
    # 另一个采样率下必须有单独一条通道能独立解释这对之和；同时检查剩下
    # 的波形，保护真正的第三个人不被误吞喵。
    cross = waves @ _matrix(alternate, voice=False).T
    order = np.argmax(cross, axis=1)
    if order[0] == order[1]:
        return None
    other, target = (alternate[i] for i in order)
    if np.linalg.norm(speech - other.audio - target.audio) > 0.18 * np.linalg.norm(
        speech
    ):
        return None
    for estimate in (combined, target):
        vote = _probe(engine, profiles, estimate)
        if vote is None or vote.top != owner or not vote.supported:
            return None
    result = _verified_pair(
        engine, profiles, speech, pair, [other, target], [old], False
    )
    if result is None:
        return None
    tracks, residual = result
    names = {c.speaker_id for c in tracks}
    # 拆分后主人必须还在名单里，旧名字也不能凭空消失
    if owner not in names or (
        old.speaker_id is not None and old.speaker_id not in names
    ):
        return None
    for track in tracks:
        track.origins += ("gallery:rejoined_voice",)
    return tracks, residual


def _next_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
    taken: dict[str, np.ndarray],
    mixture_level: float,
) -> tuple[str, np.ndarray] | None:
    """在两种采样率的 mask 里挑下一个最可信的新声音，返回 (名字, 估计波形)。

    要求两边的 mask 互相是对方的最优匹配、波形和 embedding 都够像、名字
    一致且都是 IDENTIFIED；重复出现的名字直接剔除，剩下的按解释能量排序喵。
    """
    if not native or not alternate:
        return None
    wave = _matrix(native, voice=False) @ _matrix(alternate, voice=False).T
    voice = _matrix(native, voice=True) @ _matrix(alternate, voice=True).T
    choices: dict[str, tuple[float, np.ndarray]] = {}
    duplicates = set()
    for i, j in enumerate(np.argmax(wave, axis=1)):
        # 双向都要互为最优，避免单相思的配对
        if (
            wave[i, j] < np.sqrt(0.5)
            or np.argmax(wave[:, j]) != i
            or voice[i, j] < engine._engine_config.match_threshold
        ):
            continue
        first = _probe(engine, profiles, native[i])
        second = _probe(engine, profiles, alternate[j])
        if (
            first is None
            or second is None
            or first.top in taken
            or first.top != second.top
            or first.status is not RecognitionStatus.IDENTIFIED
            or second.status is not RecognitionStatus.IDENTIFIED
            or not (first.supported or second.supported)
        ):
            continue
        if first.top in choices:
            duplicates.add(first.top)
            continue
        audio = (native[i].audio + alternate[j].audio) * 0.5
        # 优先选可重复、又能解释可观混合能量的声音，别在残差里先啃
        # 那些已经很弱的小虾米喵。
        rank = float(
            wave[i, j] * voice[i, j] * np.sqrt(np.linalg.norm(audio) / mixture_level)
        )
        choices[first.top] = rank, audio
    for name in duplicates:
        del choices[name]
    if not choices:
        return None
    owner = max(choices, key=lambda name: choices[name][0])
    return owner, choices[owner][1]


def _anonymous_tail(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    residual: np.ndarray,
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
    mixture_level: float,
) -> _SpeechCandidate | None:
    """把最后剩下的残差当一个匿名声音来验：两套 mask 和渲染结果都要对得上喵。"""
    direction = residual / max(float(np.linalg.norm(residual)), 1e-12)
    estimates = []
    for group in (native, alternate):
        if not group:
            return None
        corr = _matrix(group, voice=False) @ direction
        best = int(np.argmax(corr))
        # 残差必须明显跟某一条 mask 同向，且那条要甩开其它 mask 一个 margin
        if corr[best] < np.sqrt(0.5) or (
            len(corr) > 1
            and corr[best] - max(np.delete(corr, best))
            < engine._engine_config.match_margin
        ):
            return None
        estimates.append(group[best])
    wave = _matrix(estimates, voice=False)
    if wave[0] @ wave[1] < np.sqrt(0.5):
        return None
    audio = (estimates[0].audio + estimates[1].audio) * 0.5
    track = _analyze_local_track(engine, audio, "sepformer:gallery_rate_recursive")
    if track is None or np.linalg.norm(residual - track.audio) > 0.18 * mixture_level:
        return None
    cfg = engine._identity_config
    vectors = []
    impostor = -1.0
    for probe in (*estimates, track):
        vector = engine._track_identity_embedding(probe)
        if vector is None or (
            probe is not track and engine._stem_identity_views(probe) is None
        ):
            return None
        ranked = profiles.search(vector, top_k=2)
        # 三个视角都不许被认成任何已注册的人，否则它就不该匿名
        if decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED:
            return None
        impostor = max(impostor, ranked[0]["score"])
        vectors.append(l2_normalize(vector))
    same = min(float(a @ b) for a, b in combinations(vectors, 2))
    if same < max(cfg.match_threshold, impostor + cfg.match_margin):
        return None
    track.origins += ("gallery:anonymous_remainder",)
    return track


@dataclass
class PeelState:
    """剥到一半时的快照：当前残差、两套 mask、已经认领的源，供锚点组复用喵。"""

    residual: np.ndarray
    native: list[_SpeechCandidate]
    alternate: list[_SpeechCandidate]
    sources: dict[str, np.ndarray]


def recover_rate_crowd(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    native: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    limit: int,
    *,
    states: list[PeelState] | None = None,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """多人拥挤场景：反复分离残差、逐个剥走可信声音，直到剥不动或满员。

    每轮重新做两套采样率的 mask，取最可信的新名字从残差里减掉；收尾时
    允许挂一个匿名尾巴，并把结果和 previous 的命名、覆盖、残差逐项对账喵。
    """
    initial = len(native)
    mixture_level = float(np.linalg.norm(speech))
    residual = speech
    remaining = mixture_level
    sources: dict[str, np.ndarray] = {}
    tail = None
    while len(sources) < limit and remaining > 0.13 * mixture_level:
        if sources:
            # 第一轮沿用外部传入的 native，之后每轮都对残差重新分离
            native = rate_masks(engine, residual, band, alternate=False)
        alternate = rate_masks(engine, residual, band, alternate=True)
        if states is not None and len(native) >= 2 and len(alternate) >= 2:
            states.append(PeelState(residual, native, alternate, sources.copy()))
        chosen = _next_voice(
            engine, profiles, native, alternate, sources, mixture_level
        )
        if chosen is None:
            # 剥不动了：只有源数没退步、且满足条件时才尝试收一个匿名尾巴
            if len(sources) >= initial and (
                len(sources) == initial
                or engine.config.num_speakers > 0
                or remaining > 0.18 * mixture_level
            ):
                tail = _anonymous_tail(
                    engine, profiles, residual, native, alternate, mixture_level
                )
            break
        owner, estimate = chosen
        rest = residual - estimate
        level = float(np.linalg.norm(rest))
        # 减完残差几乎没变小，说明这个估计是假的，再剥也白搭
        if level >= 0.99 * remaining:
            break
        sources[owner] = estimate
        residual, remaining = rest, level
    count = len(sources) + int(tail is not None)
    # 人数必须比初始多；没尾巴时残差不能超过 18%；指定人数时必须刚好满员；
    # 上一轮已命名的人一个都不能弄丢。
    if (
        count <= initial
        or (tail is None and remaining > 0.18 * mixture_level)
        or (engine.config.num_speakers > 0 and count != limit)
        or any(
            c.speaker_id is not None and c.speaker_id not in sources for c in previous
        )
    ):
        return None
    tracks = []
    residual = speech.copy()
    for estimate in sources.values():
        track = _analyze_local_track(
            engine, estimate, "sepformer:gallery_rate_recursive"
        )
        if track is None:
            return None
        tracks.append(track)
        residual -= track.audio
    owners: list[str | None] = list(sources)
    if tail is not None:
        # 匿名尾巴要靠自己的两个视角互相支持，还得甩开所有已命名 track
        views = engine._stem_identity_views(tail)
        if views is None:
            return None
        same = views @ l2_normalize(tail.embedding)
        rival = np.max(views @ _matrix(tracks, voice=True).T, axis=1)
        cfg = engine._engine_config
        if min(same) < cfg.match_threshold or min(same - rival) < cfg.match_margin:
            return None
        tracks.append(tail)
        owners.append(None)
        residual -= tail.audio
    engine._assign_known_identities(tracks, snapshot=profiles)
    if any(
        track.speaker_id != name for track, name in zip(tracks, owners, strict=True)
    ):
        return None
    rendered = _matrix(tracks, voice=False)
    # 上一轮已命名的人不能被新结果抢走：若某条旧波形更像另一个新 track，
    # 且优势超过 margin，说明分派串了，整锅退回。
    for old in previous:
        if old.speaker_id is None:
            continue
        corr = np.abs((_matrix([old], voice=False) @ rendered.T)[0])
        best = int(np.argmax(corr))
        if (
            owners[best] != old.speaker_id
            and corr[best] >= np.sqrt(0.5)
            and corr[best] - corr[owners.index(old.speaker_id)]
            >= engine._identity_config.match_margin
        ):
            return None
    if np.linalg.norm(residual) > 0.18 * mixture_level or not _covers_existing(
        previous, tracks, engine.sample_rate
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual
