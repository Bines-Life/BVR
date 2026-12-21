"""Shared collaborator and state contract for decomposition mixins."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DecompositionConfig
from .types import _MusicFirstState

if TYPE_CHECKING:
    from ..config import EngineConfig
    from ..embedding import CamPlusEmbedder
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
    """Shared state contract for mixins combined into one ``Decomposer``.

    Collaborators are installed by ``service.Decomposer.__init__``. Cross-mixin
    stage methods resolve through normal MRO; ``__getattr__`` is only a typing
    fallback for those methods so the context does not duplicate their signatures.
    """

    sample_rate: int = 16000
    config: DecompositionConfig
    models: ModelPaths
    _models_dir: Path | None
    _engine_config: EngineConfig
    _speaker_model_id: str
    _speaker_model_sha256: str
    _embedder: CamPlusEmbedder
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
    _gallery_warning: str

    @property
    def _embedding_recipe_id(self) -> str:
        raise NotImplementedError

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)
