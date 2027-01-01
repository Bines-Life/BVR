"""引擎运行时：模型加载与初始化、声纹库懒加载访问、语义/降噪路由喵。"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..audio import normalize_level
from ..config import DenoiseMode, EngineConfig
from ..embedding import load_speaker_embedder
from ..enhance import GtcrnDenoiser
from ..errors import GalleryError
from ..gallery import Gallery, _GalleryFile
from ..models import (
    ModelPaths,
    default_data_dir,
    ensure_models,
    speaker_model_components,
)
from ..models.storage import resolve_models_dir
from ..semantic import SemanticAssessor
from ..types import SemanticAssessment
from ..vad import SileroSegmenter
from .state import _EngineState
from .types import _RegionInternal


class _EngineRuntimeMixin(_EngineState):
    """引擎运行时装配：加载模型、准备分离器和声纹库路径之类的杂活喵。"""

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
    ):
        """初始化配置、校验并加载所需模型、构造各子组件；声纹库本身延迟到首次访问再打开喵。"""
        if config is not None and not issubclass(type(config), EngineConfig):
            raise TypeError("config 必须是 EngineConfig 或 None")
        self.config = EngineConfig() if config is None else config
        # always 模式必须同时启用降噪器，否则配置自相矛盾。
        if (
            self.config.denoise_mode is DenoiseMode.ALWAYS
            and not self.config.enable_denoiser
        ):
            raise ValueError("denoise_mode=always requires enable_denoiser=True")
        include_denoiser = self.config.enable_denoiser
        include_semantic = self.config.enable_semantic_filter
        self._models_dir = resolve_models_dir(models_dir or None)
        # 即使首次打开库发生在另一个工作目录，仍使用构造引擎时选定的文件。
        try:
            if gallery_path is None:
                gallery_path = default_data_dir() / "voices.sqlite3"
            self._gallery_file = _GalleryFile.bind(gallery_path)
        except (GalleryError, OSError, RuntimeError, ValueError) as exc:
            # 单独分析不需要声纹库。延迟报告错误，但不在另一个目录重试解析。
            self._gallery_file = None
            self._gallery_error = f"声纹库不可用：{exc}"
        # 按所选嵌入模型拆出需要的子组件，只校验/下载真正用得到的资产。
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
        # 语义评估器需要两个文件都在才构造，缺一个就当关闭语义过滤。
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
        # 声纹库用 RLock：`gallery` property 与内部调用可能重入同一把锁。
        self._gallery: Gallery | None = None
        self._gallery_lock = threading.RLock()

    @property
    def gallery(self) -> Gallery:
        """懒加载并缓存声纹库；首次访问时才打开 SQLite，全程持锁保证线程安全喵。"""
        with self._gallery_lock:
            if self._gallery is None:
                self._gallery = Gallery(
                    self._bound_gallery().checked(allow_missing=True).path,
                    model_id=self.embedding_recipe_id,
                    model_sha256=self._speaker_model_sha256,
                    embedding_dim=self._embedder.dim,
                )
            return self._gallery

    @property
    def embedding_recipe_id(self) -> str:
        """模型加上会改变嵌入的几何/电平设置组成的配方指纹喵。"""
        return f"{self._speaker_model_id}{self.config.embedding_recipe_suffix}"

    def _bound_gallery(self) -> _GalleryFile:
        if self._gallery_file is None:
            raise GalleryError(self._gallery_error)
        return self._gallery_file

    @property
    def gallery_path(self) -> Path:
        """声纹库 SQLite 的最终路径，默认落在用户数据目录下喵。"""
        return self._bound_gallery().path

    def _semantic_assessment(self, samples: np.ndarray) -> SemanticAssessment:
        """对样本做语义评估；未启用语义过滤时直接当作纯人声喵。"""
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
        """判断能否安全地使用一次整段录音级嵌入，返回 bool 喵。

        VAD 和语义检查仍然是准入的唯一权威。录音以人声为主且时长不太长时，
        对归一化后的整段只嵌一次可以保留自然停顿和音素上下文。被拒的 VAD
        区域只有在配置的比例和单段时长上限内才允许存在，这样一点点混响尾巴
        不会卡死整段提取。否则仍走门控窗口嵌入，避免长噪声录音里的孤立人声
        被无关背景稀释掉，哼。
        """
        cfg = self.config
        rejected_ratio, rejected_seconds = cfg.full_context_rejection_limits
        accepted_regions = [region for region in regions if region.report.accepted]
        # 没有任何通过的语音区域就没法用整段嵌入。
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
        # 加 1e-9 是为了吸收浮点累加误差，边界值不该因为舍入被误拒。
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
        """在原声与降噪版本之间的路由决策；返回 (音频, 是否降噪, 语义结果, 原因, 告警)，无可用版本返回 None 喵。"""
        cfg = self.config
        raw_speech = raw_semantic.speech_probability
        raw_interference = raw_semantic.interference_probability
        has_semantic = self._semantic is not None

        # 只有 VAD 的话，唱歌、口哨、动物叫声都可能触发。绝不能让增强器
        # 把原信号里本就没有人声证据的片段“变”出人声来。
        if has_semantic and (
            raw_semantic == SemanticAssessment()
            or raw_speech < cfg.min_raw_speech_evidence
        ):
            return None

        raw_ok = (not has_semantic) or (
            raw_speech >= cfg.speech_probability_threshold
            and raw_interference <= cfg.high_interference_threshold
        )
        # 无论 off 还是 auto，原声本身过关就不折腾，直接返回原声。
        if cfg.denoise_mode is DenoiseMode.OFF or self._denoiser is None:
            if raw_ok:
                return raw_audio, False, raw_semantic, (), ()
            return None
        if cfg.denoise_mode is DenoiseMode.AUTO and raw_ok:
            return raw_audio, False, raw_semantic, (), ()

        # 降噪前后都做同样的电平归一化，避免音量差异影响后续判断。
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
        # 原声本来就不够像人声时，降噪结果至少要到 0.55 才算数，别硬凑。
        required_speech = (
            max(0.55, cfg.speech_probability_threshold)
            if has_semantic and raw_speech < cfg.speech_probability_threshold
            else cfg.speech_probability_threshold
        )
        enhanced_ok = not has_semantic or (
            final_semantic != SemanticAssessment()
            and final_speech >= required_speech
            and final_interference <= cfg.residual_interference_threshold
            and final_speech >= raw_speech - 0.10
        )
        if enhanced_ok:
            enhanced_warnings = ["denoised_for_embedding"]
            # 原声或降噪后任一方的“疑似合成人声”概率达到 0.35 就打告警。
            if (
                max(
                    raw_semantic.synthetic_probability,
                    final_semantic.synthetic_probability,
                )
                >= 0.35
            ):
                enhanced_warnings.append("possible_synthetic_speech")
            return enhanced, True, final_semantic, (), tuple(enhanced_warnings)

        # 降噪结果不行时回退：原声过关就用原声；否则高干扰但仍有明显人声的也留原声。
        if raw_ok:
            return raw_audio, False, raw_semantic, (), ("denoise_rejected_kept_raw",)
        if has_semantic and raw_speech >= 0.65 and raw_interference <= 0.85:
            return raw_audio, False, raw_semantic, (), ("high_interference_kept_raw",)
        return None
