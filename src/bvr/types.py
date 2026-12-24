"""对外暴露的结果与报告类型喵。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AnalysisStatus(str, Enum):
    """单段音频分析的总体状态喵。"""

    READY = "ready"
    NO_SPEECH = "no_speech"
    LOW_QUALITY = "low_quality"


class RecognitionStatus(str, Enum):
    """开放式识别的判定结果状态喵。"""

    IDENTIFIED = "identified"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    MULTIPLE_SPEAKERS = "multiple_speakers"
    NO_SPEECH = "no_speech"
    LOW_QUALITY = "low_quality"


class VerificationStatus(str, Enum):
    """1:1 声纹核验的状态喵。"""

    MATCH = "match"
    NO_MATCH = "no_match"
    NO_SPEECH = "no_speech"
    LOW_QUALITY = "low_quality"


@dataclass(frozen=True)
class SemanticEvent:
    """单个 AudioSet 标签及其概率喵。"""

    label: str
    probability: float


@dataclass(frozen=True)
class SemanticAssessment:
    """一段音频的语义评估摘要：语音/干扰/合成语音概率与事件列表喵。"""

    speech_probability: float = 0.0
    interference_probability: float = 0.0
    synthetic_probability: float = 0.0
    speech_events: tuple[SemanticEvent, ...] = ()
    interference_events: tuple[SemanticEvent, ...] = ()


@dataclass(frozen=True)
class QualityReport:
    """音质体检结果：电平、削波、估计 SNR 与拒绝原因喵。"""

    accepted: bool
    score: float
    peak_dbfs: float | None
    rms_dbfs: float | None
    clipping_ratio: float
    estimated_snr_db: float | None = None
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class RegionReport:
    """单个 VAD 区域的诊断报告，含是否增强与各项概率喵。"""

    index: int
    start_seconds: float
    end_seconds: float
    accepted: bool
    denoised: bool
    quality_score: float
    raw_speech_probability: float
    final_speech_probability: float
    interference_probability: float
    residual_interference_probability: float
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalysisReport:
    """一段音频的完整分析报告，是识别/核验结果的公共部分喵。"""

    status: AnalysisStatus
    reason: str
    duration_seconds: float
    speech_seconds: float
    speech_ratio: float
    quality: QualityReport
    regions: tuple[RegionReport, ...]
    model_id: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    """候选说话人及其得分与领先差距喵。"""

    speaker_id: str
    display_name: str
    score: float
    margin: float | None


@dataclass(frozen=True)
class RegionMatch:
    """声纹库里某个区域命中的说话人结果喵。"""

    index: int
    start_seconds: float
    end_seconds: float
    speaker_id: str | None
    display_name: str | None
    score: float | None


@dataclass(frozen=True)
class IdentificationResult:
    """1:N 识别结果，包含候选列表和分区间的匹配明细喵。"""

    status: RecognitionStatus
    reason: str
    speaker_id: str | None
    display_name: str | None
    score: float | None
    threshold: float
    margin: float | None
    candidates: tuple[Candidate, ...]
    region_matches: tuple[RegionMatch, ...]
    analysis: AnalysisReport


@dataclass(frozen=True)
class VerificationResult:
    """1:1 声纹核验结果喵。"""

    status: VerificationStatus
    verified: bool
    reason: str
    speaker_id: str
    display_name: str
    score: float | None
    threshold: float
    analysis: AnalysisReport


@dataclass(frozen=True)
class EnrollmentResult:
    """注册（enrollment）操作的汇总结果喵。"""

    profile_id: str
    display_name: str
    accepted_seconds: float
    sample_count: int
    quality_score: float
    consistency: float
    replaced: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfileSummary:
    """声纹库里一条说话人档案的摘要（不含向量）喵。"""

    profile_id: str
    display_name: str
    threshold: float | None
    created_at: str
    updated_at: str
    sample_count: int
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationReport:
    """阈值校准报告：EER、AUC 及目标 FAR 下的工作点喵。"""

    pairs: int
    positives: int
    negatives: int
    eer: float
    eer_threshold: float
    auc: float
    target_far: float
    threshold_at_target_far: float | None
    tar_at_target_far: float | None
