"""Small internal slot types for adaptive diarization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _ChunkSlot:
    chunk: int
    slot: int
    spans: tuple[tuple[int, int], ...]
    active_samples: int
    solo_spans: tuple[tuple[int, int], ...] = ()
    solo_samples: int = 0
    overlap_only: bool = False


@dataclass(frozen=True)
class _EmbeddedSlot:
    slot: _ChunkSlot
    embedding: np.ndarray


def _round_half_up(value: float) -> int:
    return int(np.floor(value + 0.5))
