"""Data models returned by BVR evaluation APIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SeparationCase:
    case_id: str
    mixture: Path
    references: tuple[Path, ...]
    overlap_ratio: float | None = None
    snr_db: float | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SeparationCaseResult:
    case_id: str
    reference_count: int
    estimate_count: int
    si_sdr: float
    baseline_si_sdr: float
    si_sdri: float
    pesq: float | None
    stoi: float | None
    assignment: tuple[int, ...]
    cross_talk_db: float | None = None
    max_cross_talk_db: float | None = None


@dataclass(frozen=True)
class SeparationReport:
    cases: tuple[SeparationCaseResult, ...]
    mean_si_sdr: float
    mean_baseline_si_sdr: float
    mean_si_sdri: float
    mean_pesq: float | None
    mean_stoi: float | None
    mean_cross_talk_db: float | None = None
    worst_cross_talk_db: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpeakerTrial:
    left: Path
    right: Path
    same: bool


@dataclass(frozen=True)
class SpeakerTrialScore:
    left: str
    right: str
    same: bool
    score: float


@dataclass(frozen=True)
class SpeakerEvaluationReport:
    trials: tuple[SpeakerTrialScore, ...]
    pairs: int
    positives: int
    negatives: int
    eer: float
    eer_threshold: float
    auc: float
    min_dcf: float
    min_dcf_threshold: float
    p_target: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiarizationTurn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class DiarizationMetrics:
    der: float
    jer: float
    miss_rate: float
    false_alarm_rate: float
    confusion_rate: float
    reference_speaker_count: int
    hypothesis_speaker_count: int
    collar: float
    step: float
    speaker_count_error: int = 0
    speaker_count_exact: bool = False
    track_purity: float = 0.0
    track_completeness: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
