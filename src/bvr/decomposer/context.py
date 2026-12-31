"""分解混入类之间共享的协作者和状态约定喵。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..progress import ProgressTracker
from .config import DecompositionConfig
from .types import _MusicFirstState

if TYPE_CHECKING:
    from ..config import EngineConfig
    from ..embedding import SpeakerEmbedder
    from ..enhance import GtcrnDenoiser
    from ..gallery import Gallery, GallerySearchSnapshot
    from ..models import ModelPaths
    from ..semantic import SemanticAssessor
    from ..separation import (
        SepFormerSeparator,
        SherpaDiarizer,
        SpleeterSeparator,
        TargetSpeakerExtractor,
    )
    from ..separation.variable_count import VariableCountSeparator
    from ..separation.wideband import WidebandSeparator
    from ..vad import SileroSegmenter


class _DecomposerContext:
    """组合成 `Decomposer` 的各混入类共享的状态约定喵。

    协作者由 `service.Decomposer.__init__` 装配；跨混入的阶段方法按正常 MRO
    解析，`__getattr__` 只是给这些方法的类型补丁，避免上下文里重复抄一遍签名。
    """

    # 下面这些属性由 `Decomposer.__init__` 注入，这里只声明类型
    sample_rate: int = 16000
    config: DecompositionConfig
    models: ModelPaths
    _models_dir: Path | None
    _engine_config: EngineConfig
    _speaker_model_id: str
    _speaker_model_sha256: str
    _embedder: SpeakerEmbedder
    _segmenter: SileroSegmenter
    _background_denoiser: GtcrnDenoiser | None = None
    _pending_speech_bus: np.ndarray | None = None
    _review_pruned_background: bool = False
    _semantic: SemanticAssessor | None
    _diarizer: SherpaDiarizer | None
    _extractor: TargetSpeakerExtractor | None
    _blind_separator: SepFormerSeparator | None
    _pair_separator: WidebandSeparator | None
    _variable_count: VariableCountSeparator | None
    _wideband: WidebandSeparator | None
    _blind_separation_warning: str
    _music: SpleeterSeparator | None
    _music_first_state: _MusicFirstState | None
    _gallery: Gallery | None
    _gallery_snapshot: GallerySearchSnapshot | None = None
    _identity_config: EngineConfig
    _identity_embedder: SpeakerEmbedder
    _gallery_warning: str
    _progress_tracker: ProgressTracker | None
    _speech_progress_span: tuple[float, float]

    def __getattr__(self, name: str) -> Any:
        """未知属性一律抛出 `AttributeError`，只做类型兜底不兜功能喵。"""
        raise AttributeError(name)

    def _progress_start(self, stage: str, detail: str = "") -> None:
        """开始一个顶层阶段；没有进度回调时什么也不做喵。"""
        tracker = getattr(self, "_progress_tracker", None)
        if tracker is not None:
            tracker.start(stage, detail=detail)

    def _progress_update(
        self, stage: str, fraction: float | None, detail: str = ""
    ) -> None:
        """更新顶层阶段进度；``fraction=None`` 表示当前步骤无法细分喵。"""
        tracker = getattr(self, "_progress_tracker", None)
        if tracker is not None:
            tracker.update(stage, fraction, detail=detail)

    def _progress_finish(self, stage: str, detail: str = "") -> None:
        """结束一个顶层阶段；没有进度回调时什么也不做喵。"""
        tracker = getattr(self, "_progress_tracker", None)
        if tracker is not None:
            tracker.finish(stage, detail=detail)

    def _conventional_progress(self, fraction: float | None, detail: str = "") -> None:
        """把常规分轨内部的 0~1 进度映射到语音阶段的一段区间喵。"""
        if fraction is None:
            self._progress_update("speech", None, detail)
            return
        low, high = getattr(self, "_speech_progress_span", (0.08, 0.68))
        bounded = min(1.0, max(0.0, float(fraction)))
        self._progress_update("speech", low + (high - low) * bounded, detail)

    def _embed_bounded(
        self,
        samples: np.ndarray,
        sample_rate: int | None = None,
        *,
        embedder: SpeakerEmbedder | None = None,
        config: EngineConfig | None = None,
    ) -> np.ndarray:
        """提取声纹时把长音频切成定长窗口，避免全上下文推理占用随长度增长喵。"""
        from .audio_ops import _embed_engine_bounded

        rate = self.sample_rate if sample_rate is None else sample_rate
        return _embed_engine_bounded(
            self,
            samples,
            rate,
            embedder=self._embedder if embedder is None else embedder,
            config=self._engine_config if config is None else config,
        )
