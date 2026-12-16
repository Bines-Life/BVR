"""Public result and report types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AnalysisStatus(str, Enum):
    READY = "ready"
    NO_SPEECH = "no_speech"
    LOW_QUALITY = "low_quality"


class RecognitionStatus(str, Enum):
    IDENTIFIED = "identified"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    MULTIPLE_SPEAKERS = "multiple_speakers"
    NO_SPEECH = "no_speech"
    LOW_QUALITY = "low_quality"


class VerificationStatus(str, Enum):
    MATCH = "match"
    NO_MATCH = "no_match"
    NO_SPEECH = "no_speech"
    LOW_QUALITY = "low_quality"


@dataclass(frozen=True)
class SemanticEvent:
    label: str
    probability: float


@dataclass(frozen=True)
class SemanticAssessment:
    speech_probability: float = 0.0
    interference_probability: float = 0.0
    synthetic_probability: float = 0.0
    speech_events: tuple[SemanticEvent, ...] = ()
    interference_events: tuple[SemanticEvent, ...] = ()


@dataclass(frozen=True)
class QualityReport:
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
    speaker_id: str
    display_name: str
    score: float
    margin: float | None


@dataclass(frozen=True)
class RegionMatch:
    index: int
    start_seconds: float
    end_seconds: float
    speaker_id: str | None
    display_name: str | None
    score: float | None


@dataclass(frozen=True)
class IdentificationResult:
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
    profile_id: str
    display_name: str
    threshold: float | None
    created_at: str
    updated_at: str
    sample_count: int
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationReport:
    pairs: int
    positives: int
    negatives: int
    eer: float
    eer_threshold: float
    auc: float
    target_far: float
    threshold_at_target_far: float | None
    tar_at_target_far: float | None
