"""Conventional speech-route dispatch and SepFormer frontend selection."""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import numpy as np

from ..errors import BvrError
from .audio_ops import _relative_rms
from .constants import (
    _LONG_TWO_SPEAKER_DIARIZATION_MIN_SECONDS,
    _WINDOWED_DENSE_HOP_SECONDS,
    _WINDOWED_DENSE_WINDOW_SECONDS,
    _WINDOWED_SEPARATION_WINDOW_SECONDS,
)
from .context import _DecomposerContext
from .gallery_guidance import corroborate_local_names, recover_gallery_tracks
from .gallery_native import recover_native_identities
from .gallery_overlap import recover_overlapping_tracks
from .gallery_pair import recover_short_gallery_tracks
from .gallery_peers import confirm_remaining_identity
from .types import _ConventionalState, _SpeechCandidate


class SpeechRoutingMixin(_DecomposerContext):
    """Dispatch speech extraction and coordinate frontend selection."""

    def _extract_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        # A Decomposer instance can process several files in one evaluation
        # run, so any pending music-first context must never leak across calls.
        self._music_first_state = None
        music_first = self._extract_music_first_speech_tracks(mixture_scaled)
        if music_first is not None:
            return music_first
        previous, residual, warnings = self._extract_conventional_speech_tracks(
            mixture_scaled
        )
        if (
            self.config.gallery_guided
            and self._gallery is not None
            and self._blind_separator is not None
        ):
            try:
                profiles = self._gallery.search_snapshot(include_enrollments=True)
                for recover in (
                    recover_gallery_tracks,
                    recover_overlapping_tracks,
                    recover_short_gallery_tracks,
                ):
                    guided = recover(self, mixture_scaled, previous, profiles)
                    if guided is None:
                        continue
                    previous, residual = guided
                    # The conventional track diagnostics no longer apply.
                    warnings = [
                        w for w in warnings if w.partition(":")[0].endswith("_failed")
                    ]
                    ambiguous = sum(c.identity_ambiguous for c in previous)
                    if ambiguous:
                        warnings.append(f"ambiguous_speaker_identities:{ambiguous}")
                native = recover_native_identities(
                    self, mixture_scaled, previous, profiles
                )
                if native is not None:
                    residual = mixture_scaled.copy()
                    for track in native:
                        residual -= track.audio
                    previous = native
                names_changed = native is not None or bool(
                    corroborate_local_names(self, profiles, previous)
                )
                confirmed = confirm_remaining_identity(
                    self, profiles, mixture_scaled, previous
                )
                if confirmed is not None:
                    previous = confirmed
                if names_changed or confirmed is not None:
                    warnings = [
                        w
                        for w in warnings
                        if not w.startswith("ambiguous_speaker_identities:")
                    ]
                    ambiguous = sum(c.identity_ambiguous for c in previous)
                    if ambiguous:
                        warnings.append(f"ambiguous_speaker_identities:{ambiguous}")
            except (
                BvrError,
                RuntimeError,
                ValueError,
                OSError,
                sqlite3.Error,
                np.linalg.LinAlgError,
            ) as exc:
                warnings.append(f"gallery_guidance_unavailable:{exc}")
        return previous, residual, warnings

    def _extract_conventional_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        state = self._initialize_conventional_state(mixture_scaled)
        self._run_sepformer_frontends(state)
        self._run_blind_peeling(state)
        self._extract_diarization_candidates(state)
        return self._finalize_conventional_candidates(state)

    def _initialize_conventional_state(
        self, mixture_scaled: np.ndarray
    ) -> _ConventionalState:
        cfg = self.config
        diarization = (
            self._diarizer.process(mixture_scaled, self.sample_rate)
            if self._diarizer is not None
            else None
        )
        diarization = self._extraction_diarization(diarization)
        estimated_target = (
            int(diarization.num_speakers) if diarization is not None else 0
        )
        target_count = min(
            cfg.max_speakers,
            cfg.num_speakers
            if cfg.num_speakers > 0
            else (estimated_target if estimated_target > 0 else cfg.max_speakers),
        )
        long_unknown_two_speaker = (
            diarization is not None
            and self._extractor is not None
            and cfg.num_speakers == -1
            and not cfg.continuous_sepformer_stems
            and estimated_target == 2
            and target_count == 2
            and len(mixture_scaled)
            >= round(_LONG_TWO_SPEAKER_DIARIZATION_MIN_SECONDS * self.sample_rate)
        )
        reference_diarization = diarization
        if long_unknown_two_speaker and diarization is not None:
            raw_speakers = {segment.speaker for segment in diarization.raw_segments}
            if len(raw_speakers) >= target_count:
                reference_diarization = replace(
                    diarization,
                    segments=diarization.raw_segments,
                )
        prototypes = (
            self._diarization_prototypes(mixture_scaled, reference_diarization)
            if reference_diarization is not None
            else {}
        )
        prefer_diarization_extraction = (
            long_unknown_two_speaker and len(prototypes) >= target_count
        )
        return _ConventionalState(
            mixture_scaled=mixture_scaled,
            residual=mixture_scaled.copy(),
            candidates=[],
            warnings=[],
            diarization=diarization,
            estimated_target=estimated_target,
            target_count=target_count,
            reference_diarization=reference_diarization,
            prototypes=prototypes,
            diarization_cluster_ids=set(prototypes),
            next_cluster_id=max(prototypes, default=-1) + 1,
            covered_clusters=set(),
            mismatch_rejections=0,
            crosstalk_fallbacks=0,
            frontend_candidates=[],
            allow_voxlock_residual=not prefer_diarization_extraction,
            prefer_diarization_extraction=prefer_diarization_extraction,
        )

    def _run_sepformer_frontends(self, state: _ConventionalState) -> None:
        cfg = self.config
        blind_separator = getattr(self, "_blind_separator", None)
        if blind_separator is not None and not state.prefer_diarization_extraction:
            try:
                (
                    state.residual,
                    state.candidates,
                    state.next_cluster_id,
                    state.covered_clusters,
                    frontend_fallbacks,
                    frontend_echo_collapse,
                ) = self._separate_initial_speakers(
                    state.mixture_scaled,
                    state.prototypes,
                    state.diarization_cluster_ids,
                    state.estimated_target,
                    state.next_cluster_id,
                )
                state.crosstalk_fallbacks += frontend_fallbacks
                state.frontend_candidates = list(state.candidates)
                original_count = sum(
                    "sepformer:voiceprint_recovery" not in candidate.origins
                    for candidate in state.candidates
                )
                # A fixed three-source frontend that only needed one or two
                # active streams, or whose delayed echo masks collapsed into
                # one voice, has not provided evidence of another speaker.
                state.allow_voxlock_residual = not frontend_echo_collapse and (
                    len(state.candidates) >= blind_separator.num_sources
                    or state.target_count > original_count
                )
            except (BvrError, RuntimeError, ValueError, OSError) as exc:
                state.warnings.append(f"blind_speaker_separation_failed:{exc}")

        if (
            blind_separator is not None
            and state.allow_voxlock_residual
            and state.candidates
            and not cfg.continuous_sepformer_stems
            and (
                len(state.candidates) < blind_separator.num_sources
                or max(state.estimated_target, cfg.num_speakers) > 3
            )
        ):
            self._run_sepformer_recovery(state)

        self._maybe_switch_to_windowed_separation(state, blind_separator)

    def _run_sepformer_recovery(self, state: _ConventionalState) -> None:
        try:
            candidates_before_recovery = len(state.candidates)
            (
                state.residual,
                state.candidates,
                state.next_cluster_id,
                recovered_clusters,
                recovered_fallbacks,
            ) = self._recover_speakers_with_sepformer(
                state.residual,
                state.candidates,
                state.prototypes,
                state.diarization_cluster_ids,
                state.next_cluster_id,
            )
            state.covered_clusters.update(recovered_clusters)
            state.crosstalk_fallbacks += recovered_fallbacks
            state.frontend_candidates = list(state.candidates)
            if (
                len(state.candidates) > candidates_before_recovery
                and len(state.candidates) >= 4
            ):
                residual_rms = float(
                    np.sqrt(np.mean(np.square(state.residual, dtype=np.float64)))
                )
                mixture_rms = float(
                    np.sqrt(np.mean(np.square(state.mixture_scaled, dtype=np.float64)))
                )
                # When residual recovery reaches four speakers and leaves only
                # a small fraction unexplained, later blind peeling mostly
                # amplifies separation artifacts. A substantial residual may
                # still contain speakers missed by the fixed frontend.
                if residual_rms <= 0.15 * mixture_rms:
                    state.allow_voxlock_residual = False
        except (BvrError, RuntimeError, ValueError, OSError) as exc:
            state.warnings.append(f"sepformer_residual_pass_failed:{exc}")

    def _maybe_switch_to_windowed_separation(
        self, state: _ConventionalState, blind_separator: object | None
    ) -> None:
        cfg = self.config
        window_length = round(_WINDOWED_SEPARATION_WINDOW_SECONDS * self.sample_rate)
        if not (
            blind_separator is not None
            and cfg.num_speakers == -1
            and not cfg.continuous_sepformer_stems
            and state.allow_voxlock_residual
            and len(state.mixture_scaled) > window_length
            and not (len(state.candidates) <= 2 and state.estimated_target <= 2)
        ):
            return
        pre_voxlock_residual_ratio = _relative_rms(state.residual, state.mixture_scaled)
        if pre_voxlock_residual_ratio <= 0.12:
            return
        try:
            windowed_candidates, windowed_silhouette = (
                self._separate_speakers_in_windows(state.mixture_scaled)
            )
            windowed_candidates, windowed_silhouette = self._retry_windowed_variants(
                state.mixture_scaled,
                windowed_candidates,
                windowed_silhouette,
            )
            if windowed_candidates and self._should_use_windowed_separation(
                full_count=len(state.candidates),
                windowed_count=len(windowed_candidates),
                diarization_count=state.estimated_target,
                residual_ratio=pre_voxlock_residual_ratio,
                windowed_silhouette=windowed_silhouette,
            ):
                for windowed_candidate in windowed_candidates:
                    windowed_candidate.cluster_id = state.next_cluster_id
                    state.next_cluster_id += 1
                state.candidates = windowed_candidates
                state.residual = state.mixture_scaled.copy()
                for windowed_candidate in state.candidates:
                    state.residual = state.residual - windowed_candidate.audio
                state.allow_voxlock_residual = False
                state.using_windowed_separation = True
                state.frontend_candidates = list(state.candidates)
                # Every earlier candidate has been replaced. Fallbacks from
                # the full-file frontend therefore no longer describe the
                # tracks that will reach finalization.
                state.crosstalk_fallbacks = 0
        except (BvrError, RuntimeError, ValueError, OSError) as exc:
            state.warnings.append(f"windowed_speaker_separation_failed:{exc}")

    def _retry_windowed_variants(
        self,
        mixture_scaled: np.ndarray,
        windowed_candidates: list[_SpeechCandidate],
        windowed_silhouette: float,
    ) -> tuple[list[_SpeechCandidate], float]:
        if not self._should_retry_short_windows(
            len(windowed_candidates),
            windowed_silhouette,
            self.config.max_speakers,
        ):
            return windowed_candidates, windowed_silhouette
        variants = [(windowed_candidates, windowed_silhouette)]
        for candidate_window, candidate_hop in (
            (6.0, 3.0),
            (4.0, 2.0),
            (3.0, 1.5),
            (2.5, 1.25),
        ):
            short_candidates, short_silhouette = self._separate_speakers_in_windows(
                mixture_scaled,
                window_seconds=candidate_window,
                hop_seconds=candidate_hop,
            )
            if short_candidates:
                variants.append((short_candidates, short_silhouette))
        if self._should_try_dense_overlap_window([len(item[0]) for item in variants]):
            dense_candidates, dense_silhouette = self._separate_speakers_in_windows(
                mixture_scaled,
                window_seconds=_WINDOWED_DENSE_WINDOW_SECONDS,
                hop_seconds=_WINDOWED_DENSE_HOP_SECONDS,
            )
            if dense_candidates:
                variants.append((dense_candidates, dense_silhouette))
        return self._select_windowed_result(
            variants,
            max_speakers=self.config.max_speakers,
        )
