"""Shared state contract for adaptive diarization mixins."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..diarization_types import DiarizationSegment
from ..speaker_clustering import SpeakerClusteringResult
from .types import _ChunkSlot, _EmbeddedSlot


class _AdaptiveState:
    window_shift_ratio: float
    overlap_embedding_weight: float
    min_solo_evidence_seconds: float

    segmentation_model: Path
    embedding_model: Path
    max_speakers: int
    min_speaker_eigengap: float
    min_cluster_weight_ratio: float
    min_duration_on: float
    min_duration_off: float
    boundary_padding_seconds: float
    batch_size: int
    provider: str
    num_threads: int
    sample_rate: int
    _lock: threading.RLock
    _session: Any
    _embedder: Any
    _input_name: str
    _output_name: str
    window_size: int
    receptive_field_shift: int
    receptive_field_size: int
    local_speaker_slots: int
    num_classes: int
    powerset_max_classes: int
    window_shift: int
    min_solo_evidence_samples: int
    powerset_mapping: np.ndarray
    embedding_dim: int

    def _run_segmentation(self, audio: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _build_slots(
        self, raw_labels: np.ndarray, sample_count: int
    ) -> list[_ChunkSlot]:
        raise NotImplementedError

    def _embed_slots(
        self, audio: np.ndarray, slots: list[_ChunkSlot]
    ) -> list[_EmbeddedSlot]:
        raise NotImplementedError

    def _cluster_slots(
        self, embedded: list[_EmbeddedSlot]
    ) -> tuple[SpeakerClusteringResult, np.ndarray, np.ndarray, int]:
        raise NotImplementedError

    def _finalize_raw_labels(
        self,
        raw_labels: np.ndarray,
        cluster_by_slot: dict[tuple[int, int], int],
        num_clusters: int,
        sample_count: int,
    ) -> np.ndarray:
        raise NotImplementedError

    def _segments_from_labels(
        self,
        final_labels: np.ndarray,
        embedded: list[_EmbeddedSlot],
        assignments: np.ndarray,
        silhouettes: np.ndarray,
    ) -> tuple[tuple[DiarizationSegment, ...], tuple[int, ...]]:
        raise NotImplementedError
