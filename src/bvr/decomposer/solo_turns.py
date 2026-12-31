"""利用非重叠话轮本身的声纹分轨，避免盲分离损伤原声或打乱跨轮身份。"""

from __future__ import annotations

from itertools import combinations, pairwise
from typing import NamedTuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..audio import normalize_level, rms_dbfs
from ..errors import BvrError
from ..vad import SpeechSegment
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .echo_filter import estimate_echo
from .identity_review import model_vectors, profile
from .shift_consensus import separation_views
from .stereo_validation import _simultaneous, simultaneous_frames
from .types import _SpeechCandidate

ORIGIN = "diarization:solo_turns"
ECHO_TURN_ORIGIN = "diarization:verified_echo_turns"
_MAX_TURNS = 128


def _runs(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _frame_power(x: np.ndarray, step: int) -> np.ndarray:
    """每帧均方值。仅尾帧按补零计算，避免在长录音上复制整条波形。"""
    stop = len(x) - len(x) % step
    frames = x[:stop].reshape(-1, step)
    power = np.einsum("ij,ij->i", frames, frames) / step
    if stop == len(x):
        return power
    tail = x[stop:]
    return np.append(power, (tail @ tail) / step)


def speech_turns(
    x: np.ndarray, segments: list[SpeechSegment], rate: int
) -> list[tuple[int, int]]:
    """VAD 连起来的换人点也可由深而短的停顿找到。返回未扩边的采样点区间。"""
    if not segments:
        return []
    step = rate // 100
    power = _frame_power(x, step)
    live = np.zeros(len(power), bool)
    for s in segments:
        live[s.start_sample // step : (s.end_sample + step - 1) // step] = True
    reference = float(np.quantile(power[live], 0.90))
    if reference < 1e-10:
        return []
    power /= reference
    # 相对语音下降 30/40/50 dB 时，分别要求至少 280/120/70 ms。
    # 语音内的清辅音或一个瞬间过零点不能直接触发换人。
    for floor, minimum in ((1e-3, 28), (1e-4, 12), (1e-5, 7)):
        for lo, hi in _runs(power < floor):
            if hi - lo >= minimum:
                live[lo:hi] = False
    parts = []
    for a, b in _runs(live):
        active = np.flatnonzero(power[a:b] > 1e-3)
        if len(active) < 8:
            continue
        start = int(a + active[0]) * step
        end = int(a + active[-1] + 1) * step
        parts.append((start, min(len(x), end)))
    return parts


def group_turns(rows: np.ndarray, durations: np.ndarray) -> np.ndarray | None:
    """先聚合强同人证据，再让短句与孤立发言在多个模板之间竞争。"""
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-5):
        return None
    vectors = rows / norms
    if len(vectors) <= 1:
        return np.zeros(len(vectors), dtype=int)
    # 各自空间内算余弦。任一模型偏低时惩罚均分，降低相似声线间的误并。
    pairs = np.einsum("imd,jmd->ijm", vectors, vectors)
    scores = pairs.mean(2) - np.maximum(0, (0.48, 0.33) - pairs).max(axis=2)
    distance = squareform(np.maximum(1 - scores, 0), checks=False)
    labels = fcluster(linkage(distance, method="average"), 0.46, criterion="distance")
    weights = np.minimum(durations, 3.0)
    while len(keys := np.unique(labels)) > 1:
        groups = [labels == k for k in keys]
        centers = np.stack([profile(vectors[g], weights[g]).center for g in groups])
        cosines = np.einsum("imd,jmd->ijm", centers, centers)
        strength = cosines.mean(2)
        np.fill_diagonal(strength, -1)
        options = []
        for i, group in enumerate(groups):
            j = int(strength[i].argmax())
            score = strength[i, j]
            short = durations[group].max() < 1.2
            single = group.sum() == 1
            lead = score - np.delete(strength[i], j).max()
            if lead < (0.04 if short else 0.07):
                continue
            if short and np.any(cosines[i, j] < (0.22, 0.10)):
                continue
            if not short:
                if np.any(cosines[i, j] < (0.37, 0.22)):
                    continue
                # 两个都未复现的完整发言须互选。已有多轮支持的组不能
                # 倒过来强拉一个本身更像其他人的孤立片段。
                if groups[j].sum() == 1 and (not single or strength[j].argmax() != i):
                    continue
            floor = 0.34 if short else 0.43 if single else 0.565
            if score >= floor:
                options.append((score, i, j))
        if not options:
            break
        _, i, j = max(options)
        labels[groups[i]] = keys[j]
    # 轨号按首次出现排序，与聚类树的内部编号无关。
    order = {key: i for i, key in enumerate(dict.fromkeys(labels))}
    return np.asarray([order[k] for k in labels])


def _isolated(
    engine: _DecomposerContext,
    x: np.ndarray,
    original: np.ndarray | None,
    *,
    single: bool,
) -> bool | None:
    """返回是否独立发言。缺失、空白或无效的观测返回 None，不能据此重试。"""
    diarizer = engine._diarizer
    if diarizer is None:
        return None
    rate = engine.sample_rate
    supported = False
    for start in range(0, len(x), 6 * rate):
        signals = [x[start : start + 8 * rate]]
        if original is not None:
            signals.append(original[start : start + 8 * rate])
        seen = True
        overlap = False
        raw_overlap = []
        for offset in (0, rate):
            reading = diarizer.local_activity(signals, offset)
            if reading is None:
                return None
            labels, _, hop = reading
            if (
                not isinstance(labels, np.ndarray)
                or labels.ndim != 3
                or not labels.size
                or len(labels) != len(signals)
                or not np.isfinite(labels).all()
                or not 0 < hop <= 0.1
            ):
                return None
            seen &= bool(labels[0].any())
            if (labels[0].sum(1) >= 2).sum() * hop >= 0.10:
                overlap = True
            if single and np.count_nonzero(labels[0].sum(0) * hop >= 0.10) != 1:
                return False
            if len(labels) == 2:
                raw_overlap.append((labels[1].sum(1) >= 2).sum() * hop)
        if overlap:
            return False if seen else None
        # 噪声会触发单次误报。不同窗口位置都在原音检出重叠时，不让增强抹掉弱声。
        if raw_overlap and min(raw_overlap) >= 0.10:
            return False
        supported |= seen
        if start + len(signals[0]) == len(x):
            break
    return True if supported else None


class _ReflectedTurn(NamedTuple):
    dry: np.ndarray
    excerpt: np.ndarray
    indices: range


def _reflection_blocks(
    engine: _DecomposerContext, x: np.ndarray, turns: list[tuple[int, int]]
) -> list[_ReflectedTurn] | None:
    """用静音分开声学环境，逐段消除已验证的平稳反射。仅用于核验。"""
    rate = engine.sample_rate
    if (
        not engine.config.enable_blind_speaker_separation
        or getattr(engine, "_blind_separator", None) is None
        or not 4 * rate <= len(x) <= 64 * rate
        or not 2 <= len(turns) <= 32
    ):
        return None
    step = rate // 100
    # 直流偏移不是声音。只在相邻语音之间比语音低 50 dB、持续 120 ms
    # 的深停顿中分段，避免把换气、弱音或连续混响截到另一人名下。
    power = np.var(x[: len(x) // step * step].reshape(-1, step), axis=1)
    quiet = power < 1e-5 * np.quantile(power, 0.90)
    edges = [(0, 0)]
    for i in range(1, len(turns)):
        lo = (turns[i - 1][1] + step - 1) // step
        hi = turns[i][0] // step
        valleys = _runs(quiet[lo:hi])
        if len(valleys):
            a, b = max(valleys, key=lambda pair: pair[1] - pair[0])
            if b - a >= 12:
                edges.append((int((lo + (a + b) // 2) * step), i))
    if not 2 <= len(edges) <= 8:
        return None
    edges.append((len(x), len(turns)))
    blocks = []
    spans = _padded(turns, x, rate, engine.config.diarization_boundary_padding_seconds)
    for (start, i), (end, j) in pairwise(edges):
        if not 2 * rate <= end - start <= 8 * rate:
            return None
        wet = x[start:end]
        path = estimate_echo(wet, rate)
        if path is None:
            return None
        dry = path.invert(wet)
        if not np.isfinite(dry).all() or not _isolated(engine, dry, None, single=True):
            return None
        # 与导出的语音区间相同，保留首尾弱音；不能让长静音占据半个样本。
        if sum(b - a for a, b in turns[i:j]) < 1.2 * rate:
            return None
        excerpt = np.concatenate(
            [
                dry[
                    max(0, round(a * rate) - start) : min(
                        len(dry), round(b * rate) - start
                    )
                ]
                for a, b in spans[i:j]
            ]
        )
        if len(excerpt) < 1.8 * rate:
            return None
        blocks.append(_ReflectedTurn(dry, excerpt, range(i, j)))
    return blocks


def _agree_on_turns(
    blocks: list[_ReflectedTurn],
    labels: np.ndarray,
    nets: list,
    rate: int,
) -> bool:
    """原声整轮和去反射后的前后半轮，必须独立得到相同的身份分组。"""
    if labels.max() < 1:
        return False
    expected = []
    vectors = []
    durations = []
    for block in blocks:
        indices = block.indices
        if not np.all(labels[indices] == labels[indices.start]):
            return False
        for part in np.array_split(block.excerpt, 2):
            expected.append(labels[indices.start])
            vectors.append(model_vectors(nets, normalize_level(part), rate))
            durations.append(len(part) / rate)
    actual = group_turns(np.stack(vectors), np.asarray(durations))
    return actual is not None and np.array_equal(expected, actual)


def _no_concurrent_image(engine: _DecomposerContext, dry: np.ndarray) -> bool:
    """独立盲分离仍检出同时发声时，禁止按单人裁切。"""
    level = np.linalg.norm(dry)
    if not np.isfinite(level) or level < 1e-7:
        return False
    views = separation_views(engine, dry)
    if len(views) < 3:
        return False
    size = round(0.04 * engine.sample_rate)
    stop = len(dry) // size * size
    peak = float(_frame_power(dry[:stop], size).max()) * size
    common = np.ones(stop // size, dtype=bool)
    for view in views:
        # 分离器需能解释本段的主要能量，不能将空估计当作单人证据。
        if (
            not np.isfinite(view).all()
            or np.linalg.norm(dry - view.sum(axis=0)) > 0.5 * level
        ):
            return False
        audible = [y for y in view if np.linalg.norm(y) >= 0.08 * level]
        if not audible or any(
            _simultaneous(a, b, engine.sample_rate) for a, b in combinations(audible, 2)
        ):
            return False
        # 短插话在整段中占比极低。检查每一对输出，在三个不同起点下
        # 都能定位到同一时段的并发声源，累计 120 ms 就不能按单人通过。
        concurrent = np.zeros_like(common)
        for a, b in combinations(view, 2):
            concurrent |= simultaneous_frames(a, b, engine.sample_rate, peak=peak)
        common &= concurrent
    return bool(common.sum() * size < 0.12 * engine.sample_rate)


def _padded(
    turns: list[tuple[int, int]], x: np.ndarray, rate: int, padding: float
) -> list[tuple[float, float]]:
    """把切口吸附到停顿的低能量区，保留 VAD 可能漏掉的起音和尾音。"""
    pad = round(padding * rate)
    # 只在找到稳定低谷时扩展保护带；每侧最多扩到原始预算的三倍。
    step = rate // 100
    power = _frame_power(x, step)
    loud = float(np.quantile(power, 0.9))
    starts = [max(0, a - pad) for a, _ in turns]
    ends = [min(len(x), b + pad) for _, b in turns]
    for i in range(len(turns) + 1):
        left = turns[i - 1][1] if i else 0
        right = turns[i][0] if i < len(turns) else len(x)
        lo = (left + step - 1) // step
        quiet = _runs(power[lo : right // step] < loud * 1e-4)
        valleys = quiet[quiet[:, 1] - quiet[:, 0] >= 5]
        split = (left + right) // 2
        if len(valleys):
            # 停顿可能很长，或夹杂独立的背景事件。两侧分别取最近的
            # 低谷，向内留 20 ms 淡化，不把整个空档送给某一位说话人。
            stop = (lo + int(valleys[0, 0]) + 2) * step
            start = (lo + int(valleys[-1, 1]) - 2) * step
            split = (stop + start) // 2
            if i and stop - left <= 3 * pad:
                ends[i - 1] = stop
            if i < len(turns) and right - start <= 3 * pad:
                starts[i] = start
        if i:
            ends[i - 1] = min(ends[i - 1], split)
        if i < len(turns):
            starts[i] = max(starts[i], split)
    return [(a / rate, b / rate) for a, b in zip(starts, ends, strict=True)]


def can_group_turns(engine: _DecomposerContext, *, explicit_pair: bool = False) -> bool:
    """只有另行核验未聚类活动的调用方，才可在明确两人时使用已缓存的声纹模型。"""
    cfg = engine.config
    pair = explicit_pair and cfg.num_speakers == 2 and cfg.identity_review == "auto"
    return not (
        cfg.identity_review == "off"
        or (cfg.num_speakers != -1 and not pair)
        or cfg.single == "vocal"
        or cfg.speaker_count_mode != "adaptive"
        or cfg.continuous_sepformer_stems
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_diarization
        or not cfg.enforce_extraction_consistency
        or getattr(engine, "models", None) is None
        or engine._gallery is not None
        or engine._gallery_warning
        or (cfg.identity_review == "auto" and not engine._has_identity_models())
    )


def separate_solo_turns(
    engine: _DecomposerContext,
    x: np.ndarray,
    *,
    original: np.ndarray | None = None,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """证据不全、存在重叠、已指定身份或人数时，沿用常规分离。"""
    cfg, rate = engine.config, engine.sample_rate
    if not can_group_turns(engine) or len(x) < 2 * rate:
        return None
    turns = speech_turns(x, engine._segmenter.segments(x, rate), rate)
    if not 1 <= len(turns) <= _MAX_TURNS or any(
        not 0.30 * rate <= b - a <= 8 * rate for a, b in turns
    ):
        return None
    single = len(turns) == 1
    if single and (len(x) > 8 * rate or turns[0][1] - turns[0][0] < 1.8 * rate):
        return None
    try:
        blocks = None
        isolated = _isolated(engine, x, original, single=single)
        if not isolated:
            if isolated is None or single or original is not None or cfg.gallery_guided:
                return None
            blocks = _reflection_blocks(engine, x, turns)
            if blocks is None:
                return None
    except (BvrError, ValueError, RuntimeError, OSError, np.linalg.LinAlgError):
        return None
    models, _ = engine._identity_models()
    if models is None:
        return None
    nets = [m.embed for m in models]
    durations = np.asarray([(b - a) / rate for a, b in turns])
    try:
        labels: np.ndarray | None
        if single:
            # 连续发言缺少跨轮证据。只有前后半段都指向同一声纹，才保留原声。
            a, b = turns[0]
            mid = (a + b) // 2
            front = model_vectors(nets, normalize_level(x[a:mid]), rate)
            back = model_vectors(nets, normalize_level(x[mid:b]), rate)
            if not np.all((front * back).sum(1) >= (0.50, 0.40)):
                return None
            labels = np.zeros(1, dtype=int)
        else:
            rows = np.stack(
                [model_vectors(nets, normalize_level(x[a:b]), rate) for a, b in turns]
            )
            if original is not None:
                # 降噪会把不同人的弱辅音一起抹去。按相同时间边界从原声提取
                # 主声纹，增强声纹只用于减弱共同底噪的影响。
                raw = np.stack(
                    [
                        model_vectors(nets, normalize_level(original[a:b]), rate)
                        for a, b in turns
                    ]
                )
                rows = 0.75 * raw + 0.25 * rows
            labels = group_turns(rows, durations)
        if labels is None or labels.max() >= cfg.max_speakers:
            return None
        if blocks is not None and (
            not _agree_on_turns(blocks, labels, nets, rate)
            or not all(_no_concurrent_image(engine, block.dry) for block in blocks)
        ):
            return None
        spans = _padded(turns, x, rate, cfg.diarization_boundary_padding_seconds)
        candidates = []
        residual = x.copy()
        for label in range(int(labels.max()) + 1):
            indices = np.flatnonzero(labels == label)
            if durations[indices].sum() < max(
                cfg.min_speaker_track_seconds, cfg.min_solo_evidence_seconds
            ):
                return None
            intervals = [spans[i] for i in indices]
            signal = _fade_regions(x, rate, intervals, fade_ms=cfg.fade_ms)
            excerpt = np.concatenate([x[a:b] for a, b in (turns[i] for i in indices)])
            level = rms_dbfs(excerpt)
            if level is None or level < cfg.min_track_rms_dbfs:
                return None
            speech = engine._speech_probability(normalize_level(excerpt[: 5 * rate]))
            if speech is None or speech < cfg.semantic_speech_threshold:
                return None
            candidates.append(
                _SpeechCandidate(
                    audio=signal,
                    clips=tuple((a, b, speech) for a, b in intervals),
                    embedding=engine._embed_track(signal, intervals),
                    confidence=speech,
                    origins=(ORIGIN,) if blocks is None else (ORIGIN, ECHO_TURN_ORIGIN),
                    cluster_id=label,
                )
            )
            residual -= signal
        # 防止在漏掉轻声、持续配乐或噪声时把整段混音裁到人声轨。
        limit = 0.04 if single and original is None else 0.12
        if np.linalg.norm(residual) > limit * np.linalg.norm(x):
            return None
        return candidates, residual
    except (BvrError, ValueError, RuntimeError, OSError, np.linalg.LinAlgError):
        return None
