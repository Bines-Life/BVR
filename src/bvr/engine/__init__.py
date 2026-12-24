"""声纹引擎包：负责分析、注册、辨认与验证，对外的入口只有 `VoiceprintEngine` 喵。"""

from .service import VoiceprintEngine

__all__ = ["VoiceprintEngine"]
