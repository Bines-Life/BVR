"""Concrete voiceprint engine assembled from focused behavior mixins."""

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
    """Voice activity gating, noise filtering, speaker embeddings, and matching.

    The engine never performs speech-to-text. Raw audio is decoded in memory and
    is not stored in the gallery; only embeddings and quality metadata persist.
    """
