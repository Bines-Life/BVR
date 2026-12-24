"""自适应说话人日志各个混入类共享的状态契约喵。这里只声明字段和方法签名，不放实现。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..diarization_types import DiarizationSegment
from ..speaker_clustering import SpeakerClusteringResult
from .types import _ChunkSlot, _EmbeddedSlot


class _AdaptiveState:
    """集中声明各混入类会用到的属性与钩子方法，纯类型声明，运行时不会实例化它喵。"""

    # 超参数：滑窗比例、overlap 权重与 solo 最短证据时长。
    window_shift_ratio: float
    overlap_embedding_weight: float
    min_solo_evidence_seconds: float

    # 模型路径与聚类、切分相关配置。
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
    # 运行时资源：并发锁、ONNX 会话、嵌入提取器及其输入输出名。
    _lock: threading.RLock
    _session: Any
    _embedder: Any
    _input_name: str
    _output_name: str
    # 由模型元数据解析出的窗口、感受野和 powerset 参数。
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
        """对整段波形做滑窗分段推理，返回 `(chunks, frames, slots)` 的原始标签数组。"""
        raise NotImplementedError

    def _build_slots(
        self, raw_labels: np.ndarray, sample_count: int
    ) -> list[_ChunkSlot]:
        """把原始帧标签整理成 `_ChunkSlot` 列表。"""
        raise NotImplementedError

    def _embed_slots(
        self, audio: np.ndarray, slots: list[_ChunkSlot]
    ) -> list[_EmbeddedSlot]:
        """为每个 slot 提取说话人嵌入，返回有效的 `_EmbeddedSlot` 列表。"""
        raise NotImplementedError

    def _cluster_slots(
        self, embedded: list[_EmbeddedSlot]
    ) -> tuple[SpeakerClusteringResult, np.ndarray, np.ndarray, int]:
        """对嵌入聚类并重指派未入选 slot，返回聚类结果、分配、silhouette 和入选数。"""
        raise NotImplementedError

    def _finalize_raw_labels(
        self,
        raw_labels: np.ndarray,
        cluster_by_slot: dict[tuple[int, int], int],
        num_clusters: int,
        sample_count: int,
    ) -> np.ndarray:
        """把 chunk 级 slot 标签按 cluster 映射合并成全局帧级布尔标签。"""
        raise NotImplementedError

    def _segments_from_labels(
        self,
        final_labels: np.ndarray,
        embedded: list[_EmbeddedSlot],
        assignments: np.ndarray,
        silhouettes: np.ndarray,
    ) -> tuple[tuple[DiarizationSegment, ...], tuple[int, ...]]:
        """从全局帧标签还原 `DiarizationSegment`，返回分段元组与说话人顺序。"""
        raise NotImplementedError
