"""分解各阶段共用的内部数据结构喵。

都是纯数据容器，不掺业务逻辑，别在这里加奇怪的状态副作用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..separation import DiarizationResult
from ..soundscape import SoundscapeFrame
from ..timeline import RenderMode, TimelineClip, TrackKind


@dataclass
class _SpeechCandidate:
    """一条候选语音轨：波形、活动 clips、声纹以及身份/聚类相关的各种诊断字段喵。"""

    audio: np.ndarray  # 整段采样波形
    clips: tuple[tuple[float, float, float], ...]  # (起, 止, 置信度) 三元组，单位秒
    embedding: np.ndarray
    confidence: float
    origins: tuple[str, ...]  # 来源标记链，记录它经过哪些阶段
    speaker_id: str | None = None
    display_name: str | None = None
    identity_score: float | None = None
    identity_ambiguous: bool = False  # 是否同时像多个已知说话人
    cluster_id: int | None = None
    cluster_similarity: float | None = None
    competitor_similarity: float | None = None
    crosstalk_gated_seconds: float = 0.0  # 被串扰门控压掉的总时长
    window_evidence: float | None = None
    window_support: int | None = None
    cluster_silhouette: float | None = None
    window_diagnostics: tuple[str, ...] = ()
    identity_model: str | None = None
    identity_needs_vad: bool = False  # 身份判定是否还需要再补 VAD

    @property
    def start(self) -> float:
        """第一条 clip 的起始时间；没有 clip 时返回 0.0 喵。"""
        return self.clips[0][0] if self.clips else 0.0

    @property
    def duration(self) -> float:
        """所有 clip 的时长之和（秒），clip 重叠也会被重复计入喵。"""
        return sum(end - start for start, end, _ in self.clips)


@dataclass(frozen=True)
class _WindowedSpeakerStem:
    """滑窗分离切出的某一块说话人 stem，带上它在原音频里的采样范围喵。"""

    start_sample: int
    end_sample: int
    chunk_id: int  # 该 stem 来自第几块窗口
    audio: np.ndarray
    embedding: np.ndarray
    score: float
    relative_score: float
    confidence: float
    active_intervals: tuple[tuple[float, float], ...]  # 活跃区间（秒）
    active_seconds: float


@dataclass(frozen=True)
class _RenderedTrack:
    """最终渲染出来、要交给下游时间线的声轨喵。"""

    track_id: str
    kind: TrackKind
    label: str
    audio: np.ndarray
    render_mode: RenderMode
    clips: tuple[TimelineClip, ...]
    confidence: float = 1.0
    speaker_id: str | None = None
    display_name: str | None = None
    identity_score: float | None = None
    models: tuple[str, ...] = ()  # 参与生成这条轨的模型名
    notes: tuple[str, ...] = ()  # 给诊断看的备注
    identity_review_eligible: bool = True  # 仅用于渲染后的跨话轮身份复核


@dataclass(frozen=True)
class _ClassifiedVocalRegion:
    """music-first 里被分类成人声区域的一段时间区间及其三类概率喵。"""

    start: float
    end: float
    kind: str  # 分类结果标签
    confidence: float
    speech_probability: float
    music_probability: float
    singing_probability: float

    @property
    def duration(self) -> float:
        """该区域的时长（秒）喵。"""
        return self.end - self.start


@dataclass(frozen=True)
class _MusicFirstState:
    """music-first 路径的全部状态：人声/伴奏分离结果、各类区间与路由标记喵。"""

    vocals_scaled: np.ndarray
    accompaniment_scaled: np.ndarray
    vocal_music_intervals: tuple[tuple[float, float], ...]
    music_intervals: tuple[tuple[float, float], ...]
    unclassified_intervals: tuple[tuple[float, float], ...]
    mixture_frames: tuple[SoundscapeFrame, ...]
    vocal_music_confidence: float
    music_confidence: float
    reconstruction_error: float
    route: str  # 走的是哪条 music-first 路由
    speech_turns: int
    background_models: tuple[str, ...]

    # 以下为重叠/对话相关的可选诊断字段，默认值表示「未观测」。
    overlap_residual_ratio: float | None = None
    unresolved_overlap: bool = False
    conservative_embedding_fallbacks: int = 0
    singing_rendered: np.ndarray | None = None
    transferred_singing_intervals: tuple[tuple[float, float], ...] = ()
    speech_intervals: tuple[tuple[float, float], ...] = ()
    verified_overlap_intervals: tuple[tuple[float, float], ...] = ()
    spatial_overlap_intervals: tuple[tuple[float, float], ...] = ()
    accompaniment_reference_residual: np.ndarray | None = None

    # 配乐侧（soundtrack）各种已经判定用途的区间，供后续复用与回溯。
    soundtrack_turn_intervals: tuple[tuple[float, float], ...] = ()
    soundtrack_projection_intervals: tuple[tuple[float, float], ...] = ()
    soundtrack_rejected_turns: int = 0
    soundtrack_background_turns: tuple[tuple[float, float], ...] = ()
    soundtrack_partial_turns: tuple[tuple[float, float], ...] = ()
    soundtrack_completed_dialogue: tuple[tuple[float, float], ...] = ()
    soundtrack_faint_turns: tuple[tuple[float, float], ...] = ()
    soundtrack_singing_from_background: tuple[tuple[float, float], ...] = ()
    soundtrack_singing_from_speech: tuple[tuple[float, float], ...] = ()
    soundtrack_sung_tails: tuple[tuple[float, float], ...] = ()
    soundtrack_residual_copies: tuple[tuple[float, float], ...] = ()
    soundtrack_returned_words: tuple[tuple[float, float], ...] = ()
    soundtrack_role_models: tuple[str, ...] = ()
    mixture_labels_valid: bool = False


@dataclass
class _ConventionalState:
    """一趟常规语音提取过程的可变工作状态，各阶段会就地改写它喵。"""

    mixture_scaled: np.ndarray
    residual: np.ndarray  # 尚未解释掉的残差，随剥离逐步减去
    candidates: list[_SpeechCandidate]
    warnings: list[str]
    diarization: DiarizationResult | None
    estimated_target: int  # diarization 估出的说话人数，没有 diarization 时为 0
    target_count: int  # 实际采用的目标人数，已按配置夹紧
    reference_diarization: DiarizationResult | None  # 取聚类原型时参考的那份 diarization
    prototypes: dict[int, np.ndarray]  # 聚类编号 -> 原型向量
    diarization_cluster_ids: set[int]
    next_cluster_id: int
    covered_clusters: set[int]
    mismatch_rejections: int
    crosstalk_fallbacks: int
    frontend_candidates: list[_SpeechCandidate]  # 前端刚跑完时的候选快照
    allow_voxlock_residual: bool  # 是否还允许后面的 voxlock 残差通道
    prefer_diarization_extraction: bool
    using_windowed_separation: bool = False
