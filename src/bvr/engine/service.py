"""把各个职责 mixin 拼成完整的 `VoiceprintEngine`，本体不写逻辑只做组装喵。"""

from __future__ import annotations

from .analysis import _EngineAnalysisMixin
from .enrollment import _EngineEnrollmentMixin
from .matching import _EngineMatchingMixin
from .runtime import _EngineRuntimeMixin


class VoiceprintEngine(
    _EngineAnalysisMixin,
    _EngineEnrollmentMixin,
    _EngineMatchingMixin,
    _EngineRuntimeMixin,
):
    """声纹引擎：VAD 门控、降噪、说话人嵌入与声纹匹配一条龙喵。

    引擎完全不做语音转文字；原始音频只在内存里解码，不会写进声纹库，
    持久化的只有 embedding 和质量元数据，哼，这点隐私意识还是有的。
    """
