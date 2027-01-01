"""decomposer 的公共编排与生命周期入口喵。负责装载模型、调用各条分离恢复流程，最后落盘成多轨工程。"""

from __future__ import annotations

import json
import logging
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from threading import RLock, local
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..separation.cinematic import CinematicSeparator

import numpy as np
import soundfile as sf

from .._paths import audio_path, existing_path
from ..audio import (
    AudioInput,
    levels_dbfs,
    load_audio_pair,
)
from ..config import SPEAKER_MODEL_MATCH_THRESHOLDS, EngineConfig
from ..embedding import SpeakerEmbedder, load_speaker_embedder
from ..errors import (
    AudioLoadError,
    BvrError,
    GalleryError,
    ModelError,
    ModelMismatchError,
)
from ..gallery import Gallery, _GalleryFile
from ..models import (
    SPEAKER_MODEL_IDS,
    ModelPaths,
    ensure_models,
    speaker_model_components,
)
from ..models.storage import resolve_models_dir
from ..models.sync import sepformer_uninstalled
from ..progress import ProgressCallback, ProgressStage, ProgressTracker
from ..semantic import SemanticAssessor
from ..separation import (
    SepFormerSeparator,
    SherpaDiarizer,
    SpleeterSeparator,
    TargetSpeakerExtractor,
)
from ..separation.variable_count import VariableCountSeparator
from ..separation.wideband import WidebandSeparator
from ..timeline import (
    RenderMode,
    TimelineClip,
    TimelineProject,
    Track,
    TrackKind,
)
from ..vad import SileroSegmenter
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .anchor_residual import ANCHOR_CHECK
from .audio_ops import _normalized_with_gain
from .background_rendering import SPEECH_IN_BACKGROUND, BackgroundRenderingMixin
from .candidates import CandidateMixin
from .conditioned_turns import split_mixed_turn
from .config import DecompositionConfig
from .context import _DecomposerContext
from .crowded_vocal_bus import recover_crowded_bus
from .echo_recovery import recover_echo
from .fragment_groups import ORIGIN as FRAGMENT_ORIGIN
from .gating import GatingMixin
from .identity_review import review_tracks
from .master_mix import master_tracks
from .mix_stems import remix_tracks
from .mono_consensus import recover_mono, recover_verified_pair
from .music_first import MusicFirstMixin
from .music_overlap import recover_music_overlap
from .noise_reduction import ORIGIN as DENOISE_ORIGIN
from .noise_reduction import refine_noisy_stems
from .partial_music import partial_music_dialogue
from .program_dialogue import separate_program_dialogue
from .project_metadata import ProjectMetadataMixin
from .prompted_speech import ORIGIN as PROMPTED_ORIGIN
from .prototypes import PrototypeMixin
from .publication import StagedProject, _unchanged, publish_project, track_file
from .reflected_dialogue import reflected_dialogue
from .residual_triple import ORIGIN as RESIDUAL_ORIGIN
from .residual_windows import ORIGIN as PHRASE_ORIGIN
from .sepformer_continuous import SepFormerContinuousMixin
from .sepformer_initial import SepFormerInitialMixin
from .sepformer_recovery import SepFormerRecoveryMixin
from .sepformer_windows import SepFormerWindowMixin
from .solo_turns import ORIGIN as SOLO_ORIGIN
from .soundtrack_repair import repair_soundtrack
from .speech_finalization import SpeechFinalizationMixin
from .speech_peeling import SpeechPeelingMixin
from .speech_rendering import SpeechRenderingMixin
from .speech_routing import SpeechRoutingMixin
from .stereo_recovery import recover_stereo_speakers
from .sung_transfer import transfer_sung_tracks
from .turn_export import ORIGIN as TURN_ORIGIN
from .turn_recovery import recover_turns
from .types import _MusicFirstState, _RenderedTrack
from .vocal_bus import recover_vocal_dialogue
from .window_candidate_pruning import WindowCandidatePruningMixin


def _allow_offline_separator_fallback(config: DecompositionConfig) -> bool:
    """普通 CPU 离线任务须有完整的说话人分段和 VoxLock 路线才可回退。"""
    return (
        not config.auto_download
        and config.provider == "cpu"
        and config.separator_device == "cpu"
        and config.single in ("all", "speech")
        and config.num_speakers == -1
        and config.enable_diarization
        and config.enable_target_extraction
        and config.enable_blind_speaker_discovery
        and not config.continuous_sepformer_stems
        and not config.gallery_guided
        and not config.refine_crowded_speech
        and not config.recover_dialogue_gaps
        and not config.cinematic_vocals
    )


def _select_single_tracks(
    tracks: list[_RenderedTrack], single: str
) -> list[_RenderedTrack]:
    """按 `single` 模式筛选最终导出的派生轨；母带始终由调用方另外保留喵。"""
    if single == "all":
        return tracks
    if single == "speech":
        allowed = {TrackKind.SPEECH, TrackKind.BACKGROUND}
    elif single == "vocal":
        allowed = {TrackKind.MUSIC_VOCALS}
    else:
        raise ValueError(f"不支持的 single 模式：{single}")
    return [track for track in tracks if track.kind in allowed]


# 分解任务的总体进度权重：语音分轨通常最耗时，尤其是 SepFormer 全量分离喵。
DECOMPOSE_STAGES = (
    ProgressStage("prepare", "正在加载模型与音频", 0.04),
    ProgressStage("speech", "正在提取语音分轨", 0.78),
    ProgressStage("background", "正在分析背景与音乐", 0.12),
    ProgressStage("write", "正在写出工程文件", 0.06),
)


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
    """把一段混合音频拆成对齐且带标签的多轨工程喵。"""

    sample_rate = 16000

    def __init__(
        self,
        config: DecompositionConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
        progress: ProgressCallback | None = None,
    ):
        """按配置加载所需模型并初始化各个可选分离器。

        `config` 为空时用默认 `DecompositionConfig`；开启了声纹引导却未给 `gallery_path` 会抛 `ValueError`喵。
        """
        if config is not None and not issubclass(type(config), DecompositionConfig):
            raise TypeError("config 必须是 DecompositionConfig 或 None")
        self.config = DecompositionConfig() if config is None else config
        if self.config.gallery_guided and gallery_path is None:
            raise ValueError("声纹引导分轨需要指定声纹库（--gallery）")
        # 首次进度回调也可能切换工作目录。先绑定所有会在后续使用的路径。
        self._models_dir = resolve_models_dir(models_dir or None)
        gallery = None
        if gallery_path is not None:
            try:
                gallery = _GalleryFile.bind(gallery_path)
            except GalleryError:
                pass  # 可选声纹库不可用时，在初始化结束前记录告警。
        self._progress_callback = progress
        self._progress_tracker = (
            ProgressTracker(progress, DECOMPOSE_STAGES)
            if progress is not None
            else None
        )
        self._speech_progress_span = (0.08, 0.68)
        self._progress_start("prepare", "正在检查模型")
        self._progress_update("prepare", None, "正在检查或下载模型")
        cfg = self.config
        # 宿主可能因其他业务安装了 Torch 和 SpeechBrain，但只分发核心模型。
        use_blind_separation = (
            cfg.enable_blind_speaker_separation
            and find_spec("torch") is not None
            and find_spec("speechbrain") is not None
        )
        missing_separator = (
            use_blind_separation
            and _allow_offline_separator_fallback(cfg)
            and sepformer_uninstalled(self._models_dir)
        )
        components = speaker_model_components(cfg.voiceprint_model)
        # 音乐和歌声同样需要 AudioSet 的分类证据，与是否导出环境事件轨无关。
        needs_semantic = cfg.enable_music_separation or cfg.enable_event_tracks
        needs_film_model = cfg.enable_music_separation and (
            cfg.cinematic_vocals or cfg.single == "remix"
        )
        if needs_film_model and find_spec("torch") is None:
            raise ModelError("影视音乐分离需要 PyTorch，请安装 bvr[sepformer]")
        self._review_embedders: list[SpeakerEmbedder] | None = None
        self._cinematic: CinematicSeparator | None = None
        self.models: ModelPaths = ensure_models(
            self._models_dir,
            include_cinematic=needs_film_model,
            include_denoiser=False,
            include_semantic=needs_semantic,
            include_diarization=cfg.enable_diarization,
            include_target_extraction=cfg.enable_target_extraction,
            include_blind_separation=use_blind_separation and not missing_separator,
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
        self._progress_update("prepare", 0.5, "模型文件已就绪，正在初始化推理引擎")
        self._engine_config = EngineConfig(
            num_threads=cfg.num_threads,
            provider=cfg.provider,
            auto_download=False,
            enable_denoiser=False,
            enable_semantic_filter=needs_semantic,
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
            if needs_semantic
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
                batch_size=cfg.diarization_batch_size,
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
        # 盲分离器构建失败不致命，记下告警字符串到最后写进工程 warnings 里。
        self._blind_separator: SepFormerSeparator | None = None
        self._blind_separation_warning = ""
        if cfg.enable_blind_speaker_separation:
            separator_dir = self.models.sepformer_libri3mix
            if separator_dir is None:
                if cfg.separator_device != "cpu":
                    raise ModelError("显式 GPU 分离需要安装 bvr[sepformer] 并准备模型")
                self._blind_separation_warning = (
                    "blind_speaker_separation_unavailable:缺少 SepFormer 权重，"
                    "未启用盲分离，重叠语音可能漏拆或误拆。"
                    "请运行 bvr models download 后重新创建实例"
                    if missing_separator
                    else "blind_speaker_separation_unavailable:install bvr[sepformer]"
                )
            else:
                try:
                    self._blind_separator = SepFormerSeparator(
                        separator_dir, device=cfg.separator_device
                    )
                except (
                    ImportError,
                    ModelError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    if cfg.separator_device != "cpu":
                        raise ModelError(
                            f"无法在 {cfg.separator_device} 初始化 SepFormer：{exc}"
                        ) from exc
                    self._blind_separation_warning = (
                        f"blind_speaker_separation_unavailable:{exc}"
                    )
        self._wideband = (
            WidebandSeparator(self.models.campplus.parent, cfg.auto_download)
            if self._blind_separator is not None
            else None
        )
        self._pair_separator = (
            WidebandSeparator(self.models.campplus.parent, cfg.auto_download, sources=2)
            if self._wideband is not None
            else None
        )
        self._variable_count = (
            VariableCountSeparator(self.models.campplus.parent)
            if cfg.refine_crowded_speech and self._wideband is not None
            else None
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
        # 声纹库缺失或损坏时也只是记录告警，分轨照常跑，只是不映射姓名喵。
        if gallery_path is not None:
            if gallery is not None and gallery.identity is not None:
                try:
                    self._open_identity_gallery(gallery.checked().path)
                except (
                    GalleryError,
                    ModelError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    self._gallery_warning = f"声纹库不可用：{exc}"
            else:
                self._gallery_warning = (
                    f"声纹库不可用，未给轨道映射姓名：{gallery_path}"
                )
        self._progress_update("prepare", 0.9, "模型已就绪")
        # 构造阶段的回调结束后才允许启动第一份工程。
        self._request_lock = RLock()
        self._request_thread = local()

    def _review_speaker_tracks(
        self, tracks: list[_RenderedTrack]
    ) -> tuple[list[_RenderedTrack], dict]:
        cfg = self.config
        if (
            cfg.identity_review == "off"
            or cfg.num_speakers != -1
            or self._gallery is not None
            or self._gallery_warning
            or cfg.single == "vocal"
            or not cfg.enable_blind_speaker_discovery
        ):
            return tracks, {"status": "disabled_or_fixed_identity"}
        if not any(t.kind == TrackKind.SPEECH and len(t.clips) >= 3 for t in tracks):
            return tracks, {"status": "insufficient_turns"}
        embedders, diagnostics = self._identity_models()
        if embedders is None:
            return tracks, diagnostics
        reviewed, changes = review_tracks(
            tracks,
            self.sample_rate,
            [m.embed for m in embedders],
            cfg.max_speakers,
        )
        return reviewed, {
            "status": "reviewed",
            "changes": changes,
            "recipe": "eres2net-wespeaker-turns-v1",
        }

    def _has_identity_models(self) -> bool:
        from ..models import ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL

        try:
            return self._review_embedders is not None or all(
                (self.models.campplus.parent / m.filename).is_file()
                for m in (ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL)
            )
        except OSError:
            # 自动复核允许只部署一套声纹模型，也允许宿主隔离可选权重。
            if self.config.identity_review != "auto":
                raise
            return False

    def _identity_models(self) -> tuple[list[SpeakerEmbedder] | None, dict]:
        """话轮分组和末端复核共享同一对模型与离线策略。"""
        cfg = self.config
        if self._review_embedders is None:
            root = self.models.campplus.parent
            if cfg.identity_review == "auto" and not self._has_identity_models():
                return None, {"status": "missing_cached_models"}
            try:
                paths = ensure_models(
                    root,
                    include_eres2net=True,
                    include_wespeaker_en=True,
                    include_denoiser=False,
                    include_semantic=False,
                    download=cfg.identity_review == "on" and cfg.auto_download,
                )
                self._review_embedders = [
                    self._embedder
                    if name == cfg.voiceprint_model
                    else load_speaker_embedder(
                        paths, replace(self._engine_config, embedding_model=name)
                    )[0]
                    for name in ("eres2net_base", "wespeaker_en_r34_lm")
                ]
            except (BvrError, RuntimeError, OSError, ValueError) as exc:
                if cfg.identity_review == "on":
                    raise
                return None, {
                    "status": "models_unavailable",
                    "reason": type(exc).__name__,
                }
        return self._review_embedders, {}

    def _remix_music_head(self, samples: np.ndarray) -> np.ndarray:
        if self._cinematic is None:
            from ..separation.cinematic import CinematicSeparator

            self._cinematic = CinematicSeparator(self.models.cinematic)
        return self._cinematic.music_only(samples)

    def _open_identity_gallery(self, path: Path) -> None:
        """打开声纹库，并让 identity embedder 与库里记录的模型配方保持一致。

        模型一致就复用现有 embedder；不一致时按需下载对应模型再加载，未知模型会抛 `ModelMismatchError`喵。
        """
        recipe = Gallery.stored_model_id(path)
        base = recipe.partition(":")[0] if recipe else self._speaker_model_id
        # 三种情况：与主说话人模型相同、与上次打开的 identity 模型相同、需要另加载新模型。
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

    @contextmanager
    def _exclusive_request(self) -> Iterator[None]:
        running = getattr(self, "_request_thread", None)
        if running is None:
            raise BvrError("Decomposer 尚未完成初始化")
        if getattr(running, "active", False):
            raise BvrError("回调不能重入同一个 Decomposer 实例")
        try:
            running.active = True
            # 回调可能提交另一个线程并同步等待，不能在此排队。
            if not self._request_lock.acquire(blocking=False):
                raise BvrError("同一个 Decomposer 实例正在分轨，请稍后重试")
            yield
        finally:
            # 即使刚取得锁就收到中断也能释放。未取得锁的线程不能释放别人的 RLock。
            with suppress(RuntimeError):
                self._request_lock.release()
            running.active = False

    def decompose(
        self,
        source: AudioInput,
        output_dir: Path | str,
        *,
        source_name: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> TimelineProject:
        """完整跑一遍拆分流程，把音频和 `timeline.json` 写到 `output_dir` 并返回工程对象。

        `overwrite` 关闭时非空输出目录会抛 `BvrError`；开启时只更新已登记的工程文件。
        同一实例一次只接受一个任务，并发调用或在回调中重入时立即抛出 `BvrError`。
        """
        with self._exclusive_request():
            try:
                return self._decompose(
                    source, output_dir, source_name=source_name, progress=progress
                )
            finally:
                # 只有当前任务能释放自己的整轨缓存和进度。
                self._music_first_state = None
                self._pending_speech_bus = None
                self._review_pruned_background = False
                self._progress_tracker = None

    def _decompose(
        self,
        source: AudioInput,
        output_dir: Path | str,
        *,
        source_name: str | None,
        progress: ProgressCallback | None,
    ) -> TimelineProject:
        # 先按原路径确认文件可达，再固定实际输入。回调切换目录或链接时仍解码原件。
        actual = source
        identity = None
        if isinstance(source, (str, Path)):
            source = audio_path(source)
            source_name = source_name or source.name
            try:
                actual, identity = existing_path(source)
            except (OSError, RuntimeError, ValueError, BvrError) as exc:
                raise AudioLoadError(f"无法读取音频文件：{source}") from exc
            if not stat.S_ISREG(identity.st_mode):
                raise AudioLoadError(f"需要普通音频文件：{source}")
        callback = self._progress_callback if progress is None else progress

        def render(stage: StagedProject) -> TimelineProject:
            if callback is not None and (
                callback is not self._progress_callback
                or self._progress_tracker is None
            ):
                self._progress_tracker = ProgressTracker(callback, DECOMPOSE_STAGES)
                self._progress_start("prepare", "正在准备处理")
            self._progress_update("prepare", 0.92, "正在读取并解码音频")
            if (
                isinstance(actual, Path)
                and identity is not None
                and not _unchanged(actual, identity)
            ):
                raise BvrError(f"准备期间输入音频已更改：{actual}")
            stage.verify()
            gallery = getattr(self, "_gallery", None)
            if gallery is None:
                return self._render_project(actual, stage, source_name)
            warning = self._gallery_warning
            try:
                try:
                    # 同一次任务的全部候选使用一致的身份、阈值和注册样本。
                    self._gallery_snapshot = gallery.search_snapshot(
                        include_enrollments=self.config.gallery_guided
                        and self._blind_separator is not None
                    )
                except (GalleryError, OSError, ValueError) as exc:
                    self._gallery = None
                    self._gallery_warning = f"声纹库不可用，未给轨道映射姓名：{exc}"
                return self._render_project(actual, stage, source_name)
            finally:
                self._gallery_snapshot = None
                self._gallery = gallery
                self._gallery_warning = warning

        project = publish_project(
            output_dir,
            source,
            overwrite=self.config.overwrite,
            render=render,
        )
        try:
            self._progress_finish("write", "工程已生成")
        except Exception:
            # 工程已提交，不能因最后一条通知失败而让宿主误以为需要重新分轨。
            logging.getLogger(__name__).warning(
                "工程已生成，进度回调失败", exc_info=True
            )
        return project

    def _render_project(
        self, source: AudioInput, stage: StagedProject, source_name: str | None
    ) -> TimelineProject:
        started = time.monotonic()
        source_master, analysis = load_audio_pair(source, target_rate=self.sample_rate)
        master = source_master.processing_reference
        mixture = analysis.samples
        mixture_scaled, gain = _normalized_with_gain(mixture)
        duration = master.duration_seconds
        decoded_at = time.monotonic()
        self._progress_finish("prepare", "音频已就绪")

        # 主流程：抽取语音候选后，依次尝试音乐重叠、节目对白、立体声、回声、单人/轮流等恢复手段喵。
        self._review_pruned_background = False
        self._progress_start("speech", "正在扫描语音与音乐")
        candidates, residual_scaled, speech_warnings = self._extract_speech_tracks(
            mixture_scaled
        )
        # 短语恢复还会独立尝试常规分离。只取主流程的筛选结果，
        # 不借用音乐优先分离人声或后续短语子任务的裁剪标志。
        pruned = self._review_pruned_background and self._music_first_state is None
        self._progress_update("speech", 0.70, "正在复核音乐重叠")
        candidates, residual_scaled = recover_music_overlap(
            self, master, mixture_scaled, gain, candidates, residual_scaled
        )
        self._progress_update("speech", 0.74, "正在分析节目对白")
        program = separate_program_dialogue(
            self, master, mixture_scaled, gain, candidates
        )
        if program is not None:
            candidates, residual_scaled, speech_warnings = program
        self._progress_update("speech", 0.77, "正在复核立体声说话人")
        recovered = recover_stereo_speakers(
            self, master, mixture_scaled, gain, candidates
        )
        if recovered is not None:
            candidates = recovered
            # 立体声恢复固定给出左右两条候选，残差直接从混合里减掉这两条。
            residual_scaled = mixture_scaled - candidates[0].audio - candidates[1].audio
        self._progress_update("speech", 0.80, "正在检查回声与单声道")
        echo = recover_echo(
            self, master, mixture_scaled, gain, candidates, residual_scaled
        )
        if echo is not None:
            candidates, residual_scaled = echo
        # 没走回声恢复时，单声道或左右完全一致的立体声按单声道流程再挖一遍喵。
        elif not any(SOLO_ORIGIN in c.origins for c in candidates) and (
            master.channels == 1
            or (
                master.channels == 2
                and np.array_equal(master.samples[:, 0], master.samples[:, 1])
            )
        ):
            self._progress_update("speech", 0.82, "正在补全单声道轮流发言")
            mono = recover_mono(self, mixture_scaled, candidates, residual_scaled)
            if mono is None:
                mono = recover_turns(self, mixture_scaled, candidates, residual_scaled)
            if mono is not None:
                candidates, residual_scaled = mono
            split = split_mixed_turn(self, mixture_scaled, candidates)
            if split is not None:
                candidates, residual_scaled = split
            elif mono is None:
                pair = recover_verified_pair(
                    self, mixture_scaled, candidates, residual_scaled
                )
                if pair is not None:
                    candidates, residual_scaled = pair
        self._progress_update("speech", 0.86, "正在分离对话与歌声")
        vocal = recover_vocal_dialogue(
            self, master, mixture_scaled, gain, candidates, residual_scaled
        )
        if vocal is None and self.config.refine_crowded_speech:
            vocal = recover_crowded_bus(
                self,
                master,
                mixture_scaled,
                candidates,
                residual_scaled,
                decoded=mixture,
                gain=gain,
            )
        if vocal is not None:
            candidates, residual_scaled = vocal
        self._progress_update("speech", 0.90, "正在整理歌声与配乐")
        candidates = transfer_sung_tracks(self, candidates, residual_scaled)
        self._progress_update("speech", 0.94, "正在修复配乐轨")
        candidates, residual_scaled = repair_soundtrack(
            self, mixture_scaled, candidates, residual_scaled
        )
        # 后续只复核尚未修改过的单轨结果。误报歌声和真实配乐使用不同的证据。
        spoken_pair = partial_pair = None
        if (
            master.channels == 1
            and self._pending_speech_bus is None
            and echo is None
            and vocal is None
            and self._music_first_state is not None
        ):
            spoken_pair = reflected_dialogue(self, mixture_scaled, candidates)
            if spoken_pair is not None:
                candidates, residual_scaled = spoken_pair
                self._music_first_state = None
            else:
                partial_pair = partial_music_dialogue(self, mixture_scaled, candidates)
                if partial_pair is not None:
                    candidates = partial_pair
                    residual_scaled = (
                        mixture_scaled - candidates[0].audio - candidates[1].audio
                    )
                    # 两条主讲无法证明说话人已找全。保留伴奏视图及原来的活动记录。
                    self._music_first_state = replace(
                        self._music_first_state,
                        route="partial_dialogue",
                        unresolved_overlap=True,
                    )
                    speech_warnings = [*speech_warnings, "possible_unresolved_overlap"]
        # 等重叠补人结束再分摊频谱差额，避免提前消耗轻声说话人的残差证据。
        cleaned, self._pending_speech_bus = self._pending_speech_bus, None
        if cleaned is not None and refine_noisy_stems(self, cleaned, candidates):
            residual_scaled = mixture_scaled.copy()
            for candidate in candidates:
                candidate.origins = (*candidate.origins, DENOISE_ORIGIN)
                residual_scaled -= candidate.audio
        self._progress_update("speech", 0.97, "正在渲染语音轨")
        rendered_tracks = self._speech_rendered_tracks(candidates, gain, duration)
        speech_at = time.monotonic()
        self._progress_update("speech", 0.99, "正在复核跨话轮说话人身份")
        rendered_tracks, identity_audit = self._review_speaker_tracks(rendered_tracks)
        review_at = time.monotonic()
        final_speakers = sum(t.kind == TrackKind.SPEECH for t in rendered_tracks)
        self._progress_finish("speech", "语音分轨已完成")
        music_first = self._music_first_state
        if music_first is not None and (
            vocal is not None
            or music_first.verified_overlap_intervals
            or music_first.soundtrack_projection_intervals
            or music_first.soundtrack_faint_turns
            or music_first.soundtrack_background_turns
            or (
                music_first.soundtrack_turn_intervals
                and music_first.overlap_residual_ratio is not None
            )
        ):
            # music-first 的 RMS 标记已经用最终候选重算过；
            # 背景分类也可能独立地报出同一条告警，所以先剔除再去重追加，免得重复喵。
            speech_warnings = [w for w in speech_warnings if w != SPEECH_IN_BACKGROUND]
            if music_first.unresolved_overlap:
                speech_warnings.append(SPEECH_IN_BACKGROUND)
        warnings = list(speech_warnings)
        if self._blind_separation_warning:
            warnings.append(self._blind_separation_warning)
        if self._gallery_warning:
            warnings.append(self._gallery_warning)
        # 只要有任何一条候选来自“已复核”类来源，就传重建直流分量给背景轨估计。
        checked = (
            spoken_pair is not None
            or partial_pair is not None
            or echo is not None
            or vocal is not None
            or any(
                any(
                    o in c.origins
                    for o in (
                        PROMPTED_ORIGIN,
                        ANCHOR_CHECK,
                        ACTIVITY_ORIGIN,
                        FRAGMENT_ORIGIN,
                        RESIDUAL_ORIGIN,
                        PHRASE_ORIGIN,
                        TURN_ORIGIN,
                    )
                )
                for c in candidates
            )
        )
        self._progress_start("background", "正在分析背景与事件")
        background_tracks, background_warnings = self._background_tracks(
            residual_scaled,
            mixture_scaled,
            gain,
            duration,
            reconstruction_dc=float(np.mean(mixture, dtype=np.float64))
            if checked
            else None,
            speech_tracks=() if SPEECH_IN_BACKGROUND in warnings else rendered_tracks,
        )
        rendered_tracks.extend(background_tracks)
        warnings.extend(background_warnings)
        remix = self.config.single == "remix"
        if remix:
            self._progress_update("background", 0.99, "正在从伴奏中分离剩余环境声")
            rendered_tracks, mix_warnings = remix_tracks(
                rendered_tracks, mixture, self.sample_rate, self._remix_music_head
            )
            warnings.extend(mix_warnings)
        else:
            rendered_tracks = _select_single_tracks(rendered_tracks, self.config.single)
        background_at = time.monotonic()
        self._progress_finish("background", "背景分析已完成")

        self._progress_start("write", "正在写出工程文件")
        master_path = stage.reserve("master.wav")
        # 24 位整数量化可能使原本互为相反数的两个浮点采样相差一个最低位。
        # 仅在反相路径保留原始 float32，确保再次读取母带时仍得到相同的下混。
        sf.write(
            master_path,
            source_master.samples,
            source_master.sample_rate,
            subtype="FLOAT" if source_master.inverted_stereo else "PCM_24",
        )
        self._progress_update("write", 0.12, "母带已写入，正在写入分轨")
        full_duration_ms = round(duration * 1000)
        master_rms, master_peak = levels_dbfs(np.mean(master.samples, axis=1))
        master_track = Track(
            track_id="master",
            kind=TrackKind.MASTER,
            label="Original decoded mix",
            file="master.wav",
            sample_rate=master.sample_rate,
            channels=source_master.channels,
            duration_ms=full_duration_ms,
            render_mode=RenderMode.ORIGINAL_MASTER,
            clips=(
                TimelineClip(0, full_duration_ms, labels=("master",), confidence=1.0),
            ),
            confidence=1.0,
            rms_dbfs=master_rms,
            peak_dbfs=master_peak,
            notes=("unedited decoded source; all derived tracks align to t=0",),
        )
        tracks: list[Track] = [master_track]
        track_total = len(rendered_tracks) + int(
            self.config.single != "vocal"
            and not any(t.kind == TrackKind.BACKGROUND for t in rendered_tracks)
        )
        review_background = (
            pruned
            and self.config.single == "all"
            and self._semantic is not None
            and music_first is None
            and SPEECH_IN_BACKGROUND not in warnings
            and not any(t.kind == TrackKind.MUSIC_VOCALS for t in rendered_tracks)
        )
        exported = master_tracks(
            rendered_tracks, master, self.sample_rate, self.config.single
        )
        for track_index, (item, output_audio, subtype) in enumerate(exported, 1):
            if (
                review_background
                and item.kind == TrackKind.BACKGROUND
                and self._export_has_speech(
                    output_audio,
                    master.sample_rate,
                    gain,
                    float(np.mean(mixture, dtype=np.float64)),
                )
            ):
                warnings.append(SPEECH_IN_BACKGROUND)
            relative = track_file(item.track_id, item.kind)
            sf.write(
                stage.reserve(relative),
                output_audio,
                master.sample_rate,
                subtype=subtype,
            )
            track_rms, track_peak = levels_dbfs(output_audio)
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
                    rms_dbfs=track_rms,
                    peak_dbfs=track_peak,
                    models=item.models,
                    notes=item.notes,
                )
            )
            self._progress_update(
                "write",
                0.12 + 0.78 * track_index / track_total,
                f"正在写入轨道 {track_index}/{track_total}",
            )
        # 背景虽最后写盘，工程中仍沿用原来的显示顺序。
        order = {item.track_id: i for i, item in enumerate(rendered_tracks)}
        tracks[1:] = sorted(tracks[1:], key=lambda t: order.get(t.track_id, len(order)))
        # dict.fromkeys 保序去重：告警和模型列表都只在原顺序里保留第一次出现。
        used_models = tuple(
            dict.fromkeys(model for track in tracks for model in track.models)
        )
        metadata = self._build_project_metadata(tracks, candidates, music_first, gain)
        if source_master.inverted_stereo:
            warnings.append("inverted_stereo_using_left_channel")
            metadata["analysis_downmix"] = "mono_master_left"
            if remix:
                metadata["remix_target"] = "mono_master_left"
        requested = self.config.num_speakers
        if requested > 0:
            metadata["requested_num_speakers"] = requested
            # final_speakers 在轨道筛选前统计。只导出歌声时，主动略过对白轨。
            if self.config.single != "vocal" and (
                sum(t.kind == TrackKind.SPEECH for t in tracks) != requested
            ):
                warnings.append("speech_track_count_differs_from_request")
        project = TimelineProject(
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            source_name=source_name
            or (Path(source).name if isinstance(source, (str, Path)) else "audio"),
            duration_ms=full_duration_ms,
            sample_rate=master.sample_rate,
            channels=source_master.channels,
            master_file="master.wav",
            tracks=tuple(tracks),
            warnings=tuple(dict.fromkeys(warnings)),
            models=used_models,
            processing_seconds=round(time.monotonic() - started, 3),
            metadata={
                **metadata,
                "speakers_extracted": final_speakers,
                "identity_review": identity_audit,
                "separator_device": self.config.separator_device
                if self._blind_separator is not None
                else None,
                "stage_seconds": {
                    key: round(value, 4)
                    for key, value in (
                        ("prepare_audio", decoded_at - started),
                        ("speech", speech_at - decoded_at),
                        ("identity_review", review_at - speech_at),
                        ("background_remix", background_at - review_at),
                        ("write_wavs", time.monotonic() - background_at),
                    )
                },
            },
        )
        stage.reserve("timeline.json").write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return project
