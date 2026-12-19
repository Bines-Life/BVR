"""Group music-first speech turns into anonymous speaker candidates."""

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
    """Embed projected and unprojected views for stable turn identity."""
    sources = [clean_slice]
    if projected:
        sources.append(original_slice)
    parts: list[np.ndarray] = []
    for source in sources:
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
    """Mask each turn, cluster its embedding, and merge turns by speaker."""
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
        if clean_slice.size == 0:
            continue
        first = max(0, min(len(vocals_scaled), round(start * sample_rate)))
        last = max(first, min(len(vocals_scaled), round(end * sample_rate)))
        # Keep both projected and original views when a turn was residualized.
        # Projection is bounded and may be skipped on another turn of the same
        # speaker; both views keep identity comparison stable.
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
    mapped_groups.sort(key=lambda group: min(group))

    candidates: list[_SpeechCandidate] = []
    for cluster_id, group in enumerate(mapped_groups):
        group_audio = np.zeros(len(vocals_scaled), dtype=np.float32)
        for index in group:
            group_audio += turn_audio[index]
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
