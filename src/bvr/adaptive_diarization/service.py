"""Concrete adaptive diarizer assembled from focused behavior mixins."""

from __future__ import annotations

from .process import _AdaptiveProcessMixin
from .runtime import _AdaptiveRuntimeMixin
from .slots import _AdaptiveSlotMixin
from .timeline import _AdaptiveTimelineMixin


class AdaptivePyannoteDiarizer(
    _AdaptiveProcessMixin,
    _AdaptiveTimelineMixin,
    _AdaptiveSlotMixin,
    _AdaptiveRuntimeMixin,
):
    """Cluster per-chunk speaker slots and estimate the anonymous speaker count.

    Clean solo spans are preferred for voiceprint extraction; overlap-only slots
    still contribute a lower-weight embedding. Speaker count and final clustering
    use the anonymous silhouette model instead of a fixed cosine threshold.
    """
