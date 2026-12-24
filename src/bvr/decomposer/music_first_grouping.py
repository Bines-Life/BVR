"""把 music-first 路线切出来的 speech turn 聚成匿名说话人 candidate 喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..config import EngineConfig
from ..embedding import SpeakerEmbedder, extract_windows, weighted_aggregate
from ..errors import BvrError
from .config import DecompositionConfig
from .music_first_turns import _mask_music_first_turn, _similarity_speaker_groups
from .types import _ClassifiedVocalRegion, _SpeechCandidate


def _embed_music_first_turn(
    clean_slice: np.ndarray,
    original_slice: np.ndarray,
    *,
    projected: bool,
    embedder: SpeakerEmbedder,
    engine_config: EngineConfig,
) -> np.ndarray:
    """对 projected 和 unprojected 两种视角各算一次 embedding，让 turn 身份更稳喵。"""
    sources = [clean_slice]
    # 只有做过 accompaniment projection 的 turn 才需要再补上原始视角一起平均。
    if projected:
        sources.append(original_slice)
    parts: list[np.ndarray] = []
    for source in sources:
        # 单个视角抽窗失败不算数，丢掉继续下一个，两个都不行才返回空数组喵。
        try:
            windows = extract_windows(embedder, source, engine_config)
            if windows:
                parts.append(
                    weighted_aggregate(
                        [window.embedding for window in windows],
                        [window.weight for window in windows],
                    )
                )
        except (BvrError, OSError, RuntimeError, ValueError):
            continue
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return weighted_aggregate(parts, [1.0] * len(parts))


def _group_music_first_turns(
    speech_regions: Sequence[tuple[_ClassifiedVocalRegion, float, float]],
    vocals_scaled: np.ndarray,
    accompaniment_scaled: np.ndarray,
    embedder: SpeakerEmbedder,
    engine_config: EngineConfig,
    cfg: DecompositionConfig,
    sample_rate: int,
) -> tuple[list[_SpeechCandidate], list[str], int]:
    """把每个 turn mask 出来、算 embedding、再按说话人相似度合并 turn 喵。"""
    turn_audio: list[np.ndarray] = []
    turn_embeddings: list[np.ndarray] = []
    turn_bounds: list[tuple[float, float, float]] = []
    turn_residualized: list[bool] = []
    for region, start, end in speech_regions:
        audio, clean_slice, projection = _mask_music_first_turn(
            vocals_scaled,
            accompaniment_scaled,
            sample_rate,
            active_start=region.start,
            active_end=region.end,
            start=start,
            end=end,
            fade_ms=cfg.fade_ms,
        )
        # slice 是空的说明这段 turn 没落在信号范围内，跳过别往后面塞空 embedding。
        if clean_slice.size == 0:
            continue
        first = max(0, min(len(vocals_scaled), round(start * sample_rate)))
        last = max(first, min(len(vocals_scaled), round(end * sample_rate)))
        # turn 被残差化过的话，projected 和原始两种视角都要留着喵。
        # projection 是有界的，同一个说话人的另一个 turn 可能没做投影；
        # 两个视角一起用，身份比较才不会被这种差异带偏。
        embedding = _embed_music_first_turn(
            clean_slice,
            vocals_scaled[first:last],
            projected=projection != 0.0,
            embedder=embedder,
            engine_config=engine_config,
        )
        turn_audio.append(audio)
        turn_embeddings.append(embedding)
        turn_bounds.append((start, end, region.confidence))
        turn_residualized.append(projection != 0.0)

    # 只有 embedding 非空的 turn 才有资格参与聚类，权重用 turn 时长喵。
    valid_indices = [
        index for index, embedding in enumerate(turn_embeddings) if embedding.size > 0
    ]
    groups = _similarity_speaker_groups(
        [turn_embeddings[index] for index in valid_indices],
        [turn_bounds[index][1] - turn_bounds[index][0] for index in valid_indices],
        similarity_threshold=cfg.music_first_speaker_similarity,
        max_speakers=cfg.max_speakers,
        target_speakers=max(0, cfg.num_speakers),
    )
    mapped_groups = [[valid_indices[index] for index in group] for group in groups]
    valid_set = set(valid_indices)
    unavailable_indices = [
        index for index in range(len(turn_audio)) if index not in valid_set
    ]
    warnings: list[str] = []
    fallback_count = 0
    # embedding 拿不到的 turn 不能凭空造新说话人，只能保守地并进目前最大的那个组喵。
    if unavailable_indices:
        fallback_count = len(unavailable_indices)
        warnings.append(f"speech_turn_embedding_unavailable:{fallback_count}")
        if mapped_groups:
            largest_group = max(
                range(len(mapped_groups)),
                key=lambda group_index: sum(
                    turn_bounds[index][1] - turn_bounds[index][0]
                    for index in mapped_groups[group_index]
                ),
            )
            mapped_groups[largest_group].extend(unavailable_indices)
            mapped_groups[largest_group].sort()
        else:
            mapped_groups = [unavailable_indices]
    # 组按最早出现的 turn 排序，cluster_id 才稳定，别指望字典序。
    mapped_groups.sort(key=lambda group: min(group))

    candidates: list[_SpeechCandidate] = []
    for cluster_id, group in enumerate(mapped_groups):
        # 同一说话人的 turn 逐样本相加，重叠处自然叠加，不做归一化。
        group_audio = np.zeros(len(vocals_scaled), dtype=np.float32)
        for index in group:
            group_audio += turn_audio[index]
        # 时长下限 1e-6 秒，防止加权平均时分母为零。
        durations = [
            max(1e-6, turn_bounds[index][1] - turn_bounds[index][0]) for index in group
        ]
        usable_embeddings = [
            turn_embeddings[index] for index in group if turn_embeddings[index].size > 0
        ]
        usable_weights = [
            duration
            for index, duration in zip(group, durations, strict=True)
            if turn_embeddings[index].size > 0
        ]
        group_embedding = (
            weighted_aggregate(usable_embeddings, usable_weights)
            if usable_embeddings
            else np.zeros(0, dtype=np.float32)
        )
        group_confidence = float(
            sum(
                turn_bounds[index][2] * duration
                for index, duration in zip(group, durations, strict=True)
            )
            / sum(durations)
        )
        # origins 记录这个 candidate 是怎么来的：Spleeter 人声、是否有投影、是否有兜底喵。
        origins = ["spleeter:music_first_vocals"]
        if any(turn_residualized[index] for index in group):
            origins.append("accompaniment_projection")
        if any(index in unavailable_indices for index in group):
            origins.append("embedding_unavailable_conservative_group")
        candidates.append(
            _SpeechCandidate(
                audio=group_audio,
                clips=tuple(
                    (
                        turn_bounds[index][0],
                        turn_bounds[index][1],
                        turn_bounds[index][2],
                    )
                    for index in group
                ),
                embedding=group_embedding,
                confidence=group_confidence,
                origins=tuple(origins),
                cluster_id=cluster_id,
            )
        )
    return candidates, warnings, fallback_count
