"""声纹引擎各 mixin 共享的状态契约（字段声明 + 需要由实现类提供的钩子）喵。"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..audio import AudioInput
from ..config import EngineConfig
from ..embedding import SpeakerEmbedder
from ..enhance import GtcrnDenoiser
from ..gallery import Gallery, _GalleryFile
from ..models import ModelPaths
from ..semantic import SemanticAssessor
from ..types import SemanticAssessment
from ..vad import SileroSegmenter
from .types import _AnalysisInternal, _RegionInternal


class _EngineState:
    """所有 `VoiceprintEngine` mixin 共用的字段标注与抽象钩子喵。"""

    # 下面这些属性由 `_EngineRuntimeMixin.__init__` 真正赋值，这里只做类型声明。
    config: EngineConfig
    model_paths: ModelPaths
    _models_dir: Path
    _segmenter: SileroSegmenter
    _semantic: SemanticAssessor | None
    _denoiser: GtcrnDenoiser | None
    _embedder: SpeakerEmbedder
    _speaker_model_id: str
    _speaker_model_sha256: str
    _gallery_file: _GalleryFile | None
    _gallery_error: str
    _gallery: Gallery | None
    _gallery_lock: threading.RLock

    @property
    def gallery(self) -> Gallery:
        """懒加载的声纹库对象，由运行时 mixin 实现喵。"""
        raise NotImplementedError

    @property
    def embedding_recipe_id(self) -> str:
        """模型与配方组合成的嵌入配方指纹，由运行时 mixin 实现喵。"""
        raise NotImplementedError

    @property
    def gallery_path(self) -> Path:
        """声纹库 SQLite 文件路径，由运行时 mixin 实现喵。"""
        raise NotImplementedError

    def _analyze_internal(self, source: AudioInput) -> _AnalysisInternal:
        """分析音频的内部入口，返回报告与嵌入等中间结果喵。"""
        raise NotImplementedError

    def _semantic_assessment(self, samples: np.ndarray) -> SemanticAssessment:
        """对样本做人声/干扰语义打分，由运行时 mixin 实现喵。"""
        raise NotImplementedError

    def _select_variant(
        self,
        raw_audio: np.ndarray,
        raw_semantic: SemanticAssessment,
    ) -> (
        tuple[np.ndarray, bool, SemanticAssessment, tuple[str, ...], tuple[str, ...]]
        | None
    ):
        """在原声与降噪版本之间二选一，都不过关时返回 None 喵。"""
        raise NotImplementedError

    def _can_use_full_context_embedding(
        self,
        *,
        duration_seconds: float,
        raw_region_count: int,
        regions: Sequence[_RegionInternal],
        speech_ratio: float,
    ) -> bool:
        """判断是否允许走整段上下文嵌入，由运行时 mixin 实现喵。"""
        raise NotImplementedError
