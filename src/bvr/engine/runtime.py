"""Model initialization, gallery access, and semantic routing for the engine."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..audio import normalize_level
from ..config import DenoiseMode, EngineConfig
from ..embedding import load_speaker_embedder
from ..enhance import GtcrnDenoiser
from ..gallery import Gallery
from ..models import (
    ModelPaths,
    default_data_dir,
    default_models_dir,
    ensure_models,
    speaker_model_components,
)
from ..semantic import SemanticAssessor
from ..types import SemanticAssessment
from ..vad import SileroSegmenter
from .state import _EngineState
from .types import _RegionInternal


class _EngineRuntimeMixin(_EngineState):
    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
    ):
        self.config = config or EngineConfig()
        if (
            self.config.denoise_mode is DenoiseMode.ALWAYS
            and not self.config.enable_denoiser
        ):
            raise ValueError("denoise_mode=always requires enable_denoiser=True")
        include_denoiser = self.config.enable_denoiser
        include_semantic = self.config.enable_semantic_filter
        self._models_dir = (
            Path(models_dir).expanduser() if models_dir else default_models_dir()
        )
        components = speaker_model_components(self.config.embedding_model)
        self.model_paths: ModelPaths = ensure_models(
            self._models_dir,
            include_denoiser=include_denoiser,
            include_semantic=include_semantic,
            include_eres2net="eres2net_base" in components,
            include_wespeaker_en="wespeaker_en_r34_lm" in components,
            include_titanet="titanet_large" in components,
            download=self.config.auto_download,
        )
        self._segmenter = SileroSegmenter(self.model_paths.silero_vad, self.config)
        self._semantic = (
            SemanticAssessor(
                self.model_paths.audio_tagger_model,
                self.model_paths.audio_tagger_labels,
                self.config,
            )
            if include_semantic
            and self.model_paths.audio_tagger_model
            and self.model_paths.audio_tagger_labels
            else None
        )
        self._denoiser = (
            GtcrnDenoiser(self.model_paths.gtcrn, self.config)
            if include_denoiser and self.model_paths.gtcrn is not None
            else None
        )
        self._embedder, self._speaker_model_sha256 = load_speaker_embedder(
            self.model_paths, self.config
        )
        self._speaker_model_id = self._embedder.model_id
        self._gallery_path = (
            Path(gallery_path).expanduser()
            if gallery_path is not None
            else default_data_dir() / "voices.sqlite3"
        )
        self._gallery: Gallery | None = None
        self._gallery_lock = threading.RLock()

    @property
    def gallery(self) -> Gallery:
        with self._gallery_lock:
            if self._gallery is None:
                self._gallery = Gallery(
                    self._gallery_path,
                    model_id=self.embedding_recipe_id,
                    model_sha256=self._speaker_model_sha256,
                    embedding_dim=self._embedder.dim,
                )
            return self._gallery

    @property
    def embedding_recipe_id(self) -> str:
        """Fingerprint of model plus geometry/level settings that change embeddings."""
        return f"{self._speaker_model_id}{self.config.embedding_recipe_suffix}"

    @property
    def gallery_path(self) -> Path:
        return self._gallery_path

    def _semantic_assessment(self, samples: np.ndarray) -> SemanticAssessment:
        if self._semantic is None:
            return SemanticAssessment(
                speech_probability=1.0, interference_probability=0.0
            )
        return self._semantic.assess(samples, self.config.sample_rate)

    def _can_use_full_context_embedding(
        self,
        *,
        duration_seconds: float,
        raw_region_count: int,
        regions: Sequence[_RegionInternal],
        speech_ratio: float,
    ) -> bool:
        """Return whether one natural recording-level embedding is safe to use.

        VAD and semantic checks remain authoritative for eligibility. When the
        recording is speech-dominated and the input is not too long, embedding
        the normalized recording once preserves natural pauses and phonetic
        context. Rejected VAD regions are allowed only within the configured
        span ratio and per-region limits; this prevents a brief reverberation
        tail artifact from blocking full-context extraction. Otherwise we keep
        the gated window embedding so isolated speech inside a long noisy
        recording cannot be diluted by unrelated background audio.
        """
        cfg = self.config
        rejected_ratio, rejected_seconds = cfg.full_context_rejection_limits
        accepted_regions = [region for region in regions if region.report.accepted]
        if not accepted_regions:
            return False
        rejected_durations = [
            max(0.0, region.report.end_seconds - region.report.start_seconds)
            for region in regions
            if not region.report.accepted
        ]
        candidate_duration = sum(
            max(0.0, region.report.end_seconds - region.report.start_seconds)
            for region in regions
        )
        rejected_duration = sum(rejected_durations)
        rejection_within_ratio = (
            rejected_duration <= rejected_ratio * candidate_duration + 1e-9
        )
        rejection_within_region_limit = all(
            duration <= rejected_seconds + 1e-9 for duration in rejected_durations
        )
        return (
            cfg.use_full_context_embedding
            and raw_region_count > 0
            and len(regions) == raw_region_count
            and rejection_within_ratio
            and rejection_within_region_limit
            and duration_seconds <= cfg.full_context_max_seconds
            and speech_ratio >= cfg.min_full_context_speech_ratio
        )

    def _select_variant(
        self,
        raw_audio: np.ndarray,
        raw_semantic: SemanticAssessment,
    ) -> (
        tuple[np.ndarray, bool, SemanticAssessment, tuple[str, ...], tuple[str, ...]]
        | None
    ):
        cfg = self.config
        raw_speech = raw_semantic.speech_probability
        raw_interference = raw_semantic.interference_probability
        has_semantic = self._semantic is not None

        # VAD alone can fire on singing, whistles, or animals. Never let the
        # enhancer invent speech that had no speech evidence in the raw signal.
        if has_semantic and raw_speech < cfg.min_raw_speech_evidence:
            return None

        raw_ok = (not has_semantic) or (
            raw_speech >= cfg.speech_probability_threshold
            and raw_interference <= cfg.high_interference_threshold
        )
        if cfg.denoise_mode is DenoiseMode.OFF or self._denoiser is None:
            if raw_ok:
                return raw_audio, False, raw_semantic, (), ()
            return None
        if cfg.denoise_mode is DenoiseMode.AUTO and raw_ok:
            return raw_audio, False, raw_semantic, (), ()

        base = normalize_level(
            raw_audio,
            target_rms_dbfs=cfg.target_rms_dbfs,
            peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
        )
        enhanced = normalize_level(
            self._denoiser.denoise(base, cfg.sample_rate),
            target_rms_dbfs=cfg.target_rms_dbfs,
            peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
        )
        final_semantic = self._semantic_assessment(enhanced)
        final_speech = final_semantic.speech_probability
        final_interference = final_semantic.interference_probability
        required_speech = (
            max(0.55, cfg.speech_probability_threshold)
            if has_semantic and raw_speech < cfg.speech_probability_threshold
            else cfg.speech_probability_threshold
        )
        enhanced_ok = not has_semantic or (
            final_speech >= required_speech
            and final_interference <= cfg.residual_interference_threshold
            and final_speech >= raw_speech - 0.10
        )
        if enhanced_ok:
            enhanced_warnings = ["denoised_for_embedding"]
            if (
                max(
                    raw_semantic.synthetic_probability,
                    final_semantic.synthetic_probability,
                )
                >= 0.35
            ):
                enhanced_warnings.append("possible_synthetic_speech")
            return enhanced, True, final_semantic, (), tuple(enhanced_warnings)

        if raw_ok:
            return raw_audio, False, raw_semantic, (), ("denoise_rejected_kept_raw",)
        if has_semantic and raw_speech >= 0.65 and raw_interference <= 0.85:
            return raw_audio, False, raw_semantic, (), ("high_interference_kept_raw",)
        return None
