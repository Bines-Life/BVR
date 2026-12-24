"""分解混入类之间共享的协作者和状态约定喵。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DecompositionConfig
from .types import _MusicFirstState

if TYPE_CHECKING:
    from ..config import EngineConfig
    from ..embedding import SpeakerEmbedder
    from ..gallery import Gallery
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
    _identity_config: EngineConfig
    _identity_embedder: SpeakerEmbedder
    _gallery_warning: str

    def __getattr__(self, name: str) -> Any:
        """未知属性一律抛出 `AttributeError`，只做类型兜底不兜功能喵。"""
        raise AttributeError(name)
