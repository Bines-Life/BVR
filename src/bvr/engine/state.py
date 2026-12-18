"""Shared state contract for the voiceprint engine mixins."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..audio import AudioInput
from ..config import EngineConfig
from ..embedding import CamPlusEmbedder
from ..enhance import GtcrnDenoiser
from ..gallery import Gallery
from ..models import ModelPaths
from ..semantic import SemanticAssessor
from ..types import SemanticAssessment
from ..vad import SileroSegmenter
from .types import _AnalysisInternal, _RegionInternal


class _EngineState:
    """Annotated state shared by all ``VoiceprintEngine`` mixins."""

    config: EngineConfig
    model_paths: ModelPaths
    _models_dir: Path
    _segmenter: SileroSegmenter
    _semantic: SemanticAssessor | None
    _denoiser: GtcrnDenoiser | None
    _embedder: CamPlusEmbedder
    _speaker_model_id: str
    _speaker_model_sha256: str
    _gallery_path: Path
    _gallery: Gallery | None
    _gallery_lock: threading.RLock

    @property
    def gallery(self) -> Gallery:
        raise NotImplementedError

    @property
    def embedding_recipe_id(self) -> str:
        raise NotImplementedError

    @property
    def gallery_path(self) -> Path:
        raise NotImplementedError

    def _analyze_internal(self, source: AudioInput) -> _AnalysisInternal:
        raise NotImplementedError

    def _semantic_assessment(self, samples: np.ndarray) -> SemanticAssessment:
        raise NotImplementedError

    def _select_variant(
        self,
        raw_audio: np.ndarray,
        raw_semantic: SemanticAssessment,
    ) -> (
        tuple[np.ndarray, bool, SemanticAssessment, tuple[str, ...], tuple[str, ...]]
        | None
    ):
        raise NotImplementedError

    def _can_use_full_context_embedding(
        self,
        *,
        duration_seconds: float,
        raw_region_count: int,
        regions: Sequence[_RegionInternal],
        speech_ratio: float,
    ) -> bool:
        raise NotImplementedError
