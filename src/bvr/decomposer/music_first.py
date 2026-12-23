"""Music-first decomposition, turn grouping, overlap detection, and fallback."""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import numpy as np

from ..audio import (
    normalize_level,
)
from ..errors import BvrError, ModelError
from ..soundscape import (
    SoundscapeAnalyzer,
)
from ..timeline import (
    merge_intervals,
)
from .audio_ops import (
    _fade_regions,
)
from .constants import (
    _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO,
    _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR,
    _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
    _MUSIC_FIRST_MIN_DIARIZATION_OVERLAP_SECONDS,
    _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_RATIO,
    _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_SECONDS,
)
from .context import _DecomposerContext
from .gallery_pair import recover_short_gallery_tracks
from .music_first_activity import (
    _add_isolated_quiet_speech_activity,
    _classify_vocal_regions,
    _detect_vocal_activity,
    _fit_music_stems,
    _merge_classified_vocal_regions,
    _pad_classified_vocal_regions,
)
from .music_first_grouping import _group_music_first_turns
from .music_first_turns import (
    _has_speaker_overlap,
    _signal_residual_ratio,
    _split_music_first_speech_regions,
)
from .types import (
    _MusicFirstState,
    _SpeechCandidate,
)


class MusicFirstMixin(_DecomposerContext):
    """Music-first decomposition, turn grouping, overlap detection, and fallback."""

    def _extract_music_first_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]] | None:
        """Separate vocals from accompaniment before speech diarization.

        Spleeter is used only when the full mixture contains sustained music
        evidence and the two fitted stems reconstruct that mixture accurately.
        Speech-only recordings therefore stay on the established SepFormer /
        VoxLock route.
        """
        cfg = self.config
        music = getattr(self, "_music", None)
        semantic = getattr(self, "_semantic", None)
        embedder = getattr(self, "_embedder", None)
        if (
            music is None
            or semantic is None
            or embedder is None
            or not cfg.enable_music_separation
            or not cfg.enable_event_tracks
            or len(mixture_scaled) == 0
        ):
            return None
        sample_rate = int(getattr(self, "sample_rate", 16000))
        duration = len(mixture_scaled) / float(sample_rate)
        analyzer = SoundscapeAnalyzer(
            semantic,
            window_seconds=cfg.event_window_seconds,
            hop_seconds=cfg.event_hop_seconds,
            confidence_threshold=cfg.event_threshold,
        )
        mixture_frames = tuple(analyzer.frames(mixture_scaled, sample_rate))
        strong_music_seconds = 0.0
        strong_music_scores: list[float] = []
        for frame in mixture_frames:
            scores = dict(frame.scores)
            evidence = max(scores.get("music", 0.0), scores.get("singing", 0.0))
            if evidence >= 0.50:
                strong_music_seconds += frame.end - frame.start
                strong_music_scores.append(evidence)
        required_music_seconds = max(
            _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_SECONDS,
            duration * _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_RATIO,
        )
        if strong_music_seconds < required_music_seconds:
            return None
        try:
            raw_vocals, raw_accompaniment = music.separate(mixture_scaled, sample_rate)
        except (ModelError, OSError, RuntimeError, ValueError):
            return None
        fitted = _fit_music_stems(mixture_scaled, raw_vocals, raw_accompaniment)
        if fitted is None:
            return None
        vocals_scaled, accompaniment_scaled, reconstruction_error = fitted
        if reconstruction_error > _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR:
            return None
        activity = _detect_vocal_activity(
            vocals_scaled, accompaniment_scaled, sample_rate
        )
        activity = _add_isolated_quiet_speech_activity(
            activity,
            vocals_scaled,
            accompaniment_scaled,
            mixture_frames,
            sample_rate,
        )
        if sum(end - start for start, end in activity) < max(
            _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
            cfg.min_speaker_track_seconds,
        ):
            return None
        classified = _classify_vocal_regions(
            activity,
            mixture_frames,
            speech_threshold=max(0.50, cfg.semantic_speech_threshold),
            event_threshold=max(0.35, cfg.event_threshold),
        )
        merged_regions = _merge_classified_vocal_regions(classified)
        padded_regions = _pad_classified_vocal_regions(
            merged_regions,
            padding=cfg.diarization_boundary_padding_seconds,
            duration=duration,
        )
        # Activity detection already includes conservative frame guards. Do
        # not re-introduce the full silence/music guard as speech clip time;
        # that made short turns start in the accompaniment before the voice.
        speech_regions = [
            (region, region.start, region.end)
            for region in merged_regions
            if region.kind == "speech"
        ]
        if speech_regions:
            speech_regions = _split_music_first_speech_regions(
                speech_regions,
                vocals_scaled,
                accompaniment_scaled,
                embedder,
                self._engine_config,
                sample_rate,
                similarity_threshold=cfg.music_first_speaker_similarity,
            )
        vocal_music_regions = [
            (region, start, end)
            for region, start, end in padded_regions
            if region.kind == "vocal_music"
        ]
        unclassified_regions = [
            (region, start, end)
            for region, start, end in padded_regions
            if region.kind == "other"
        ]
        vocal_music_intervals = tuple(
            (start, end) for _, start, end in vocal_music_regions
        )
        vocal_music_audio = _fade_regions(
            vocals_scaled,
            sample_rate,
            vocal_music_intervals,
            fade_ms=cfg.fade_ms,
        )
        music_intervals = tuple(
            merge_intervals(
                [
                    (frame.start, frame.end)
                    for frame in mixture_frames
                    if max(
                        dict(frame.scores).get("music", 0.0),
                        dict(frame.scores).get("singing", 0.0),
                    )
                    >= max(0.35, cfg.event_threshold)
                ],
                max_gap_seconds=max(1.0, cfg.event_hop_seconds * 1.5),
                min_duration_seconds=cfg.min_event_track_seconds,
            )
        )
        if not music_intervals:
            music_intervals = vocal_music_intervals
        vocal_music_confidence = (
            sum(
                region.confidence * (end - start)
                for region, start, end in vocal_music_regions
            )
            / max(
                1e-9,
                sum(end - start for _, start, end in vocal_music_regions),
            )
            if vocal_music_regions
            else 0.0
        )
        unclassified_intervals = tuple(
            (start, end) for _, start, end in unclassified_regions
        )
        warnings: list[str] = []
        unclassified_seconds = sum(end - start for start, end in unclassified_intervals)
        if unclassified_seconds > 0.0:
            warnings.append(
                f"unclassified_vocal_activity_seconds={unclassified_seconds:.3f}"
            )

        speech_vocal_scaled = _fade_regions(
            vocals_scaled,
            sample_rate,
            [(start, end) for _, start, end in speech_regions],
            fade_ms=cfg.fade_ms,
        )
        route = "turn_grouping"
        candidates: list[_SpeechCandidate] = []
        overlap_residual_ratio: float | None = None
        unresolved_overlap = False
        conservative_embedding_fallbacks = 0
        diarizer = getattr(self, "_diarizer", None)
        overlap_detected = False
        if diarizer is not None and speech_regions:
            try:
                overlap_result = diarizer.process(
                    normalize_level(
                        speech_vocal_scaled,
                        target_rms_dbfs=self._engine_config.target_rms_dbfs,
                        peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
                    ),
                    sample_rate,
                )
                raw_segments = (
                    overlap_result.raw_segments
                    if overlap_result.raw_segments
                    else overlap_result.segments
                )
                overlap_detected = _has_speaker_overlap(
                    raw_segments,
                    _MUSIC_FIRST_MIN_DIARIZATION_OVERLAP_SECONDS,
                )
            except (BvrError, OSError, RuntimeError, ValueError):
                overlap_detected = False
        if overlap_detected:
            conventional = self._extract_conventional_speech_tracks(speech_vocal_scaled)
            conventional_candidates, _, conventional_warnings = conventional
            if conventional_candidates:
                candidates = [
                    replace(
                        candidate,
                        origins=tuple(
                            dict.fromkeys(
                                (*candidate.origins, "spleeter:music_first_vocals")
                            )
                        ),
                    )
                    for candidate in conventional_candidates
                ]
                warnings.extend(conventional_warnings)
                route = "overlap_separation"
                extracted_speech = np.zeros_like(speech_vocal_scaled)
                for candidate in candidates:
                    extracted_speech += candidate.audio
                overlap_residual_ratio = _signal_residual_ratio(
                    speech_vocal_scaled, extracted_speech
                )
                if overlap_residual_ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO:
                    unresolved_overlap = True
                    warnings.append("possible_unresolved_speech_in_background")
            else:
                unresolved_overlap = True
                warnings.append("possible_unresolved_overlap")

        if not candidates:
            candidates, turn_warnings, conservative_embedding_fallbacks = (
                _group_music_first_turns(
                    speech_regions,
                    vocals_scaled,
                    accompaniment_scaled,
                    embedder,
                    self._engine_config,
                    cfg,
                    sample_rate,
                )
            )
            warnings.extend(turn_warnings)
            if getattr(self, "_gallery", None) is not None:
                warnings.extend(self._assign_known_identities(candidates))
            candidates.sort(key=lambda item: item.start)
        if (
            cfg.gallery_guided
            and candidates
            and self._gallery is not None
            and self._blind_separator is not None
        ):
            try:
                pair = recover_short_gallery_tracks(
                    self,
                    speech_vocal_scaled,
                    candidates,
                    self._gallery.search_snapshot(),
                    allow_turn_merges=route == "turn_grouping",
                    allow_dense=False,
                )
            except (
                BvrError,
                OSError,
                RuntimeError,
                ValueError,
                sqlite3.Error,
                np.linalg.LinAlgError,
            ) as exc:
                pair = None
                warnings.append(f"gallery_guidance_unavailable:{exc}")
            if pair is not None:
                candidates, _ = pair
                for track in candidates:
                    track.origins += ("spleeter:music_first_vocals",)
                route = "gallery_pair"
                overlap_residual_ratio = _signal_residual_ratio(
                    speech_vocal_scaled, candidates[0].audio + candidates[1].audio
                )
                unresolved_overlap = (
                    overlap_residual_ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
                )
                warnings = [
                    w
                    for w in warnings
                    if w.startswith("unclassified_vocal_activity_seconds=")
                    or w.partition(":")[0].endswith("_failed")
                ]
                if unresolved_overlap:
                    warnings.append("possible_unresolved_speech_in_background")
                ambiguous = sum(c.identity_ambiguous for c in candidates)
                if ambiguous:
                    warnings.append(f"ambiguous_speaker_identities:{ambiguous}")
                conservative_embedding_fallbacks = 0
        residual = mixture_scaled.copy()
        for candidate in candidates:
            residual = residual - candidate.audio
        residual = np.ascontiguousarray(residual - vocal_music_audio, dtype=np.float32)
        self._music_first_state = _MusicFirstState(
            vocals_scaled=vocals_scaled,
            accompaniment_scaled=accompaniment_scaled,
            vocal_music_intervals=vocal_music_intervals,
            music_intervals=music_intervals,
            unclassified_intervals=unclassified_intervals,
            mixture_frames=mixture_frames,
            vocal_music_confidence=vocal_music_confidence,
            music_confidence=float(np.mean(strong_music_scores)),
            reconstruction_error=reconstruction_error,
            route=route,
            speech_turns=len(speech_regions),
            speech_intervals=tuple((s, e) for _, s, e in speech_regions),
            background_models=tuple(
                dict.fromkeys(
                    (
                        "spleeter",
                        "audio-tagger",
                        *(
                            ("voxlock",)
                            if any(
                                "voxlock" in origin
                                for candidate in candidates
                                for origin in candidate.origins
                            )
                            else ()
                        ),
                        *(
                            ("sepformer-libri3mix",)
                            if any(
                                origin.startswith("sepformer:")
                                for candidate in candidates
                                for origin in candidate.origins
                            )
                            else ()
                        ),
                    )
                )
            ),
            overlap_residual_ratio=overlap_residual_ratio,
            unresolved_overlap=unresolved_overlap,
            conservative_embedding_fallbacks=conservative_embedding_fallbacks,
        )
        return candidates, residual, warnings
