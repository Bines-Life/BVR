"""Public decomposer orchestration and lifecycle entry point."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import (
    AudioInput,
    load_audio,
    load_master_audio,
    peak_dbfs,
    rms_dbfs,
)
from ..config import SPEAKER_MODEL_MATCH_THRESHOLDS, EngineConfig
from ..embedding import load_speaker_embedder
from ..errors import BvrError, GalleryError, ModelError, ModelMismatchError
from ..gallery import Gallery
from ..models import (
    SPEAKER_MODEL_IDS,
    ModelPaths,
    ensure_models,
    speaker_model_components,
)
from ..semantic import SemanticAssessor
from ..separation import (
    SepFormerSeparator,
    SherpaDiarizer,
    SpleeterSeparator,
    TargetSpeakerExtractor,
)
from ..timeline import (
    RenderMode,
    TimelineClip,
    TimelineProject,
    Track,
    TrackKind,
)
from ..vad import SileroSegmenter
from .audio_ops import (
    _normalized_with_gain,
    _resample_to_master,
)
from .background_rendering import BackgroundRenderingMixin
from .candidates import CandidateMixin
from .config import DecompositionConfig
from .context import _DecomposerContext
from .gating import GatingMixin
from .music_first import MusicFirstMixin
from .project_metadata import ProjectMetadataMixin
from .prototypes import PrototypeMixin
from .sepformer_continuous import SepFormerContinuousMixin
from .sepformer_initial import SepFormerInitialMixin
from .sepformer_recovery import SepFormerRecoveryMixin
from .sepformer_windows import SepFormerWindowMixin
from .speech_finalization import SpeechFinalizationMixin
from .speech_peeling import SpeechPeelingMixin
from .speech_rendering import SpeechRenderingMixin
from .speech_routing import SpeechRoutingMixin
from .types import (
    _MusicFirstState,
    _RenderedTrack,
)
from .window_candidate_pruning import WindowCandidatePruningMixin


class Decomposer(
    BackgroundRenderingMixin,
    SpeechRenderingMixin,
    MusicFirstMixin,
    SpeechPeelingMixin,
    SpeechFinalizationMixin,
    ProjectMetadataMixin,
    SpeechRoutingMixin,
    SepFormerWindowMixin,
    SepFormerRecoveryMixin,
    SepFormerContinuousMixin,
    SepFormerInitialMixin,
    CandidateMixin,
    GatingMixin,
    PrototypeMixin,
    WindowCandidatePruningMixin,
    _DecomposerContext,
):
    """Convert one mixed audio input into an aligned, labeled multitrack project."""

    sample_rate = 16000

    def __init__(
        self,
        config: DecompositionConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
    ):
        self.config = config or DecompositionConfig()
        if self.config.gallery_guided and gallery_path is None:
            raise ValueError("声纹引导分轨需要指定声纹库（--gallery）")
        cfg = self.config
        self._models_dir = Path(models_dir).expanduser() if models_dir else None
        use_blind_separation = (
            cfg.enable_blind_speaker_separation
            and find_spec("torch") is not None
            and find_spec("speechbrain") is not None
        )
        components = speaker_model_components(cfg.voiceprint_model)
        self.models: ModelPaths = ensure_models(
            self._models_dir,
            include_denoiser=False,
            include_semantic=cfg.enable_event_tracks,
            include_diarization=cfg.enable_diarization,
            include_target_extraction=cfg.enable_target_extraction,
            include_blind_separation=use_blind_separation,
            include_music_separation=cfg.enable_music_separation,
            include_eres2net=(
                "eres2net_base" in components
                or (
                    cfg.enable_diarization
                    and cfg.diarization_embedding == "eres2net_base"
                )
            ),
            include_wespeaker_en="wespeaker_en_r34_lm" in components,
            include_titanet="titanet_large" in components,
            download=cfg.auto_download,
        )
        self._engine_config = EngineConfig(
            num_threads=cfg.num_threads,
            provider=cfg.provider,
            auto_download=False,
            enable_denoiser=False,
            enable_semantic_filter=cfg.enable_event_tracks,
            embedding_model=cfg.voiceprint_model,
            use_full_context_embedding=cfg.use_full_context_embedding,
            legacy_raw_context=cfg.legacy_raw_context,
        )
        self._embedder, self._speaker_model_sha256 = load_speaker_embedder(
            self.models, self._engine_config
        )
        self._speaker_model_id = self._embedder.model_id
        self._segmenter = SileroSegmenter(self.models.silero_vad, self._engine_config)
        self._semantic = (
            SemanticAssessor(
                self.models.audio_tagger_model,
                self.models.audio_tagger_labels,
                self._engine_config,
            )
            if cfg.enable_event_tracks
            and self.models.audio_tagger_model is not None
            and self.models.audio_tagger_labels is not None
            else None
        )
        self._diarizer = (
            SherpaDiarizer(
                self.models.pyannote_segmentation,
                self.models.speaker_model(cfg.diarization_embedding)[0],
                num_speakers=cfg.num_speakers,
                cluster_threshold=cfg.cluster_threshold,
                speaker_count_mode=cfg.speaker_count_mode,
                min_speaker_eigengap=cfg.min_speaker_eigengap,
                min_cluster_weight_ratio=cfg.min_cluster_weight_ratio,
                min_solo_evidence_seconds=cfg.min_solo_evidence_seconds,
                max_speakers=cfg.max_speakers,
                min_duration_on=cfg.min_duration_on,
                min_duration_off=cfg.min_duration_off,
                boundary_padding_seconds=cfg.diarization_boundary_padding_seconds,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
            if cfg.enable_diarization and self.models.pyannote_segmentation is not None
            else None
        )
        self._extractor = (
            TargetSpeakerExtractor(
                self.models.voxlock_enroll,
                self.models.voxlock_chunk,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
            if cfg.enable_target_extraction
            and self.models.voxlock_enroll is not None
            and self.models.voxlock_chunk is not None
            else None
        )
        self._blind_separator: SepFormerSeparator | None = None
        self._blind_separation_warning = ""
        if cfg.enable_blind_speaker_separation:
            separator_dir = self.models.sepformer_libri3mix
            if separator_dir is None:
                self._blind_separation_warning = (
                    "blind_speaker_separation_unavailable:install bvr[sepformer]"
                )
            else:
                try:
                    self._blind_separator = SepFormerSeparator(separator_dir)
                except (
                    ImportError,
                    ModelError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    self._blind_separation_warning = (
                        f"blind_speaker_separation_unavailable:{exc}"
                    )
        self._music = (
            SpleeterSeparator(
                self.models.spleeter_vocals,
                self.models.spleeter_accompaniment,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
            if cfg.enable_music_separation
            and self.models.spleeter_vocals is not None
            and self.models.spleeter_accompaniment is not None
            else None
        )
        self._music_first_state: _MusicFirstState | None = None
        self._gallery: Gallery | None = None
        self._identity_config = self._engine_config
        self._identity_embedder = self._embedder
        self._gallery_warning = ""
        if gallery_path is not None:
            path = Path(gallery_path).expanduser()
            if path.is_file():
                try:
                    self._open_identity_gallery(path)
                except (
                    GalleryError,
                    ModelError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    self._gallery_warning = f"声纹库不可用：{exc}"
            else:
                self._gallery_warning = f"声纹库不存在，未给轨道映射姓名：{path}"

    def _open_identity_gallery(self, path: Path) -> None:
        recipe = Gallery.stored_model_id(path)
        base = recipe.partition(":")[0] if recipe else self._speaker_model_id
        if base == self._speaker_model_id:
            config, embedder = self._engine_config, self._embedder
            fingerprint = self._speaker_model_sha256
        elif self._gallery is not None and base == self._identity_embedder.model_id:
            config, embedder = self._identity_config, self._identity_embedder
            fingerprint = self._gallery.model_sha256
        else:
            name = next(
                (key for key, value in SPEAKER_MODEL_IDS.items() if value == base), None
            )
            if name is None:
                raise ModelMismatchError(f"声纹库使用未知模型 {base}")
            config = replace(
                self._engine_config,
                embedding_model=name,
                match_threshold=SPEAKER_MODEL_MATCH_THRESHOLDS[name],
            )
            components = speaker_model_components(name)
            paths = ensure_models(
                self._models_dir,
                include_denoiser=False,
                include_semantic=False,
                include_eres2net="eres2net_base" in components,
                include_wespeaker_en="wespeaker_en_r34_lm" in components,
                include_titanet="titanet_large" in components,
                download=self.config.auto_download,
            )
            embedder, fingerprint = load_speaker_embedder(paths, config)
        gallery = Gallery(
            path,
            model_id=base + config.embedding_recipe_suffix,
            model_sha256=fingerprint,
            embedding_dim=embedder.dim,
        )
        self._identity_config, self._identity_embedder, self._gallery = (
            config,
            embedder,
            gallery,
        )

    def decompose(
        self,
        source: AudioInput,
        output_dir: Path | str,
        *,
        source_name: str | None = None,
    ) -> TimelineProject:
        started = time.monotonic()
        output = Path(output_dir).expanduser()
        if output.exists() and any(output.iterdir()) and not self.config.overwrite:
            raise BvrError(f"输出目录非空：{output}；如需覆盖请显式启用 overwrite")
        if output.exists() and self.config.overwrite:
            tracks_path = output / "tracks"
            if tracks_path.is_dir():
                shutil.rmtree(tracks_path)
            for name in ("master.wav", "timeline.json"):
                (output / name).unlink(missing_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        master = load_master_audio(source)
        analysis = load_audio(source, target_rate=self.sample_rate)
        mixture = analysis.samples
        mixture_scaled, gain = _normalized_with_gain(mixture)
        duration = master.duration_seconds

        candidates, residual_scaled, speech_warnings = self._extract_speech_tracks(
            mixture_scaled
        )
        rendered_tracks: list[_RenderedTrack] = []
        rendered_tracks.extend(self._speech_rendered_tracks(candidates, gain, duration))
        warnings = list(speech_warnings)
        if self._blind_separation_warning:
            warnings.append(self._blind_separation_warning)
        if self._gallery_warning:
            warnings.append(self._gallery_warning)
        background_tracks, background_warnings = self._background_tracks(
            residual_scaled, mixture_scaled, gain, duration
        )
        rendered_tracks.extend(background_tracks)
        warnings.extend(background_warnings)
        music_first = getattr(self, "_music_first_state", None)

        master_path = output / "master.wav"
        sf.write(master_path, master.samples, master.sample_rate, subtype="PCM_24")
        tracks_dir = output / "tracks"
        tracks_dir.mkdir(parents=True, exist_ok=True)
        full_duration_ms = round(duration * 1000)
        master_track = Track(
            track_id="master",
            kind=TrackKind.MASTER,
            label="Original decoded mix",
            file="master.wav",
            sample_rate=master.sample_rate,
            channels=master.channels,
            duration_ms=full_duration_ms,
            render_mode=RenderMode.ORIGINAL_MASTER,
            clips=(
                TimelineClip(0, full_duration_ms, labels=("master",), confidence=1.0),
            ),
            confidence=1.0,
            rms_dbfs=rms_dbfs(np.mean(master.samples, axis=1)),
            peak_dbfs=peak_dbfs(np.mean(master.samples, axis=1)),
            notes=("unedited decoded source; all derived tracks align to t=0",),
        )
        tracks: list[Track] = [master_track]
        for item in rendered_tracks:
            output_audio = _resample_to_master(item.audio, self.sample_rate, master)
            output_audio = np.clip(output_audio, -1.0, 1.0).astype(
                np.float32, copy=False
            )
            relative = f"tracks/{item.track_id}.wav"
            sf.write(
                output / relative, output_audio, master.sample_rate, subtype="PCM_24"
            )
            tracks.append(
                Track(
                    track_id=item.track_id,
                    kind=item.kind,
                    label=item.label,
                    file=relative,
                    sample_rate=master.sample_rate,
                    channels=1,
                    duration_ms=full_duration_ms,
                    render_mode=item.render_mode,
                    clips=item.clips,
                    speaker_id=item.speaker_id,
                    display_name=item.display_name,
                    confidence=float(np.clip(item.confidence, 0.0, 1.0)),
                    identity_score=item.identity_score,
                    rms_dbfs=rms_dbfs(output_audio),
                    peak_dbfs=peak_dbfs(output_audio),
                    models=item.models,
                    notes=item.notes,
                )
            )
        used_models = tuple(
            dict.fromkeys(model for track in tracks for model in track.models)
        )
        project = TimelineProject(
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            source_name=source_name
            or (Path(source).name if isinstance(source, (str, Path)) else "audio"),
            duration_ms=full_duration_ms,
            sample_rate=master.sample_rate,
            channels=master.channels,
            master_file="master.wav",
            tracks=tuple(tracks),
            warnings=tuple(dict.fromkeys(warnings)),
            models=used_models,
            processing_seconds=round(time.monotonic() - started, 3),
            metadata=self._build_project_metadata(
                tracks, candidates, music_first, gain
            ),
        )
        (output / "timeline.json").write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return project
