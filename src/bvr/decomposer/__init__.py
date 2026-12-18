"""Timeline-based multitrack audio decomposition."""

from .config import DecompositionConfig
from .service import Decomposer

__all__ = [
    "Decomposer",
    "DecompositionConfig",
]
