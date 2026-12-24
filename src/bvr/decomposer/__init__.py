"""基于时间线的多轨音频分解包，对外只暴露 `Decomposer` 和 `DecompositionConfig` 两个入口喵。"""

from .config import DecompositionConfig
from .service import Decomposer

__all__ = [
    "Decomposer",
    "DecompositionConfig",
]
