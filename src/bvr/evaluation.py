"""Reproducible separation, speaker-trial, and diarization evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve, resample_poly

from .audio import load_audio
from .calibration import compute_calibration
from .errors import AudioLoadError, CalibrationError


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


def si_sdr(estimate: np.ndarray, reference: np.ndarray, *, eps: float = 1e-10) -> float:
    """Scale-invariant SDR in dB for one estimate/reference pair."""
    target = np.asarray(reference, dtype=np.float64).reshape(-1)
    estimated = np.asarray(estimate, dtype=np.float64).reshape(-1)
    length = max(len(target), len(estimated))
    if len(target) < length:
        target = np.pad(target, (0, length - len(target)))
    if len(estimated) < length:
        estimated = np.pad(estimated, (0, length - len(estimated)))
    target = target - np.mean(target)
    estimated = estimated - np.mean(estimated)
    target_energy = float(np.dot(target, target))
    if target_energy <= eps:
        return -60.0
    alpha = float(np.dot(estimated, target) / (target_energy + eps))
    projected = alpha * target
    noise = estimated - projected
    ratio = float(np.dot(projected, projected) / (np.dot(noise, noise) + eps))
    return float(np.clip(10.0 * np.log10(max(ratio, 1e-12)), -60.0, 60.0))


def _optional_audio_metrics(
    estimate: np.ndarray, reference: np.ndarray, sample_rate: int
) -> tuple[float | None, float | None]:
    est = np.clip(np.asarray(estimate, dtype=np.float32), -1.0, 1.0)
    ref = np.clip(np.asarray(reference, dtype=np.float32), -1.0, 1.0)
    pesq_value = None
    stoi_value = None
    if sample_rate in {8000, 16000} and len(est) >= int(sample_rate * 0.25):
        try:
            from pesq import pesq

            mode = "wb" if sample_rate == 16000 else "nb"
            pesq_value = float(pesq(sample_rate, ref, est, mode))
        except Exception:  # noqa: BLE001 - optional metric must not abort evaluation
            pesq_value = None
        try:
            from pystoi import stoi

            stoi_value = float(stoi(ref, est, sample_rate, extended=False))
        except Exception:  # noqa: BLE001 - optional metric must not abort evaluation
            stoi_value = None
    return pesq_value, stoi_value


def permutation_metrics(
    mixture: np.ndarray,
    estimates: Sequence[np.ndarray],
    references: Sequence[np.ndarray],
    *,
    sample_rate: int = 16000,
    compute_audio_metrics: bool = True,
) -> tuple[float, float, float, float | None, float | None, tuple[int, ...]]:
    """Return system SI-SDR, mixture baseline, SI-SDRi, PESQ/STOI, and assignment."""
    if not references:
        raise ValueError("至少需要一条参考轨")
    target_count = len(references)
    available = list(estimates)
    if not available:
        available = [np.zeros_like(references[0], dtype=np.float32)]
    length = max(
        [len(mixture)]
        + [len(item) for item in references]
        + [len(item) for item in available]
    )

    def padded(item: np.ndarray) -> np.ndarray:
        array = np.asarray(item, dtype=np.float32).reshape(-1)
        if len(array) < length:
            array = np.pad(array, (0, length - len(array)))
        return array[:length]

    mix = padded(mixture)
    refs = [padded(item) for item in references]
    ests = [padded(item) for item in available]
    if len(ests) < target_count:
        ests.extend(
            np.zeros(length, dtype=np.float32) for _ in range(target_count - len(ests))
        )
    assignments = permutations(range(len(ests)), target_count)
    best = None
    for assignment in assignments:
        scores = [
            si_sdr(ests[source], refs[index]) for index, source in enumerate(assignment)
        ]
        mean_score = float(np.mean(scores))
        if best is None or mean_score > best[0]:
            best = (mean_score, assignment)
    assert best is not None
    system_score, assignment = best
    baseline = float(np.mean([si_sdr(mix, ref) for ref in refs]))
    pesq_values, stoi_values = [], []
    if compute_audio_metrics:
        for index, source in enumerate(assignment):
            pesq_value, stoi_value = _optional_audio_metrics(
                ests[source], refs[index], sample_rate
            )
            if pesq_value is not None:
                pesq_values.append(pesq_value)
            if stoi_value is not None:
                stoi_values.append(stoi_value)
    pesq_mean = float(np.mean(pesq_values)) if pesq_values else None
    stoi_mean = float(np.mean(stoi_values)) if stoi_values else None
    return (
        system_score,
        baseline,
        system_score - baseline,
        pesq_mean,
        stoi_mean,
        tuple(assignment),
    )


def projection_cross_talk_db(
    estimates: Sequence[np.ndarray],
    references: Sequence[np.ndarray],
    assignment: Sequence[int],
    *,
    eps: float = 1e-10,
) -> tuple[float | None, ...]:
    """Estimate leakage from other reference speakers in each assigned track.

    The assigned estimate is projected onto the subspace spanned by all clean
    reference tracks. Energy on the assigned reference is treated as target
    signal; energy on the remaining reference directions is treated as
    cross-talk. Non-reference artifacts are intentionally excluded so this
    metric measures speaker leakage rather than general separation quality.
    """
    if len(references) < 2 or not assignment:
        return tuple(None for _ in assignment)
    length = max(
        [len(item) for item in estimates]
        + [len(item) for item in references]
        + [0]
    )
    if length == 0:
        return tuple(None for _ in assignment)

    def padded(item: np.ndarray) -> np.ndarray:
        vector = np.asarray(item, dtype=np.float64).reshape(-1)
        if len(vector) < length:
            vector = np.pad(vector, (0, length - len(vector)))
        vector = vector[:length]
        return vector - float(np.mean(vector))

    reference_matrix = np.stack([padded(item) for item in references], axis=1)
    values: list[float | None] = []
    for reference_index, estimate_index in enumerate(assignment):
        if (
            reference_index >= len(references)
            or estimate_index < 0
            or estimate_index >= len(estimates)
        ):
            values.append(None)
            continue
        estimate = padded(estimates[estimate_index])
        coefficients, *_ = np.linalg.lstsq(reference_matrix, estimate, rcond=None)
        target_component = coefficients[reference_index] * reference_matrix[
            :, reference_index
        ]
        residual_component = reference_matrix @ coefficients - target_component
        target_energy = float(np.dot(target_component, target_component))
        other_energy = float(np.dot(residual_component, residual_component))
        if target_energy <= eps and other_energy <= eps:
            values.append(-60.0)
            continue
        ratio = max(other_energy, eps) / max(target_energy, eps)
        values.append(float(np.clip(10.0 * np.log10(ratio), -60.0, 60.0)))
    return tuple(values)


def load_separation_manifest(
    path: Path | str, *, limit: int | None = None
) -> list[SeparationCase]:
    manifest = Path(path)
    cases: list[SeparationCase] = []
    for line_number, raw in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        row = json.loads(raw)
        references = row.get("references") or []
        if not isinstance(references, list) or not references:
            raise ValueError(f"第 {line_number} 行缺少 references")
        cases.append(
            SeparationCase(
                case_id=str(row.get("id") or f"case-{line_number}"),
                mixture=Path(row["mixture"]),
                references=tuple(Path(item) for item in references),
                overlap_ratio=row.get("overlap_ratio"),
                snr_db=row.get("snr_db"),
                metadata=row.get("metadata") or {},
            )
        )
        if limit is not None and len(cases) >= limit:
            break
    if not cases:
        raise ValueError("分离清单没有有效条目")
    return cases


def librimix_manifest(
    root: Path | str,
    *,
    subset: str = "test",
    mode: str = "min",
    sample_rate: int = 16000,
    limit: int | None = None,
) -> list[SeparationCase]:
    """Discover standard LibriMix / SparseLibriMix directory layouts."""
    root = Path(root)
    candidates = [
        root / f"wav{sample_rate // 1000}k" / mode / subset,
        root / f"wav{sample_rate // 1000}k" / subset / mode,
        root / mode / subset,
        root / subset / mode,
        root / subset,
    ]
    directory = next((item for item in candidates if item.is_dir()), None)
    if directory is None:
        raise ValueError(f"未找到 LibriMix 目录：{root}")
    mixture_dir = next(
        (
            directory / name
            for name in ("mix_both", "mix_clean")
            if (directory / name).is_dir()
        ),
        None,
    )
    if mixture_dir is None:
        raise ValueError(f"未找到 mix_both 或 mix_clean：{directory}")
    stem_dirs = [
        directory / name for name in ("s1", "s2", "s3") if (directory / name).is_dir()
    ]
    if not stem_dirs:
        raise ValueError(f"未找到 s1/s2/s3 参考轨：{directory}")
    cases = []
    for mixture in sorted(mixture_dir.glob("*.wav")):
        refs = [
            stem / mixture.name for stem in stem_dirs if (stem / mixture.name).is_file()
        ]
        if len(refs) != len(stem_dirs):
            continue
        cases.append(
            SeparationCase(
                case_id=mixture.stem,
                mixture=mixture,
                references=tuple(refs),
                metadata={"dataset": "LibriMix", "mode": mode, "subset": subset},
            )
        )
    if not cases:
        raise ValueError("LibriMix 目录没有完整 mixture/reference 配对")
    if limit is not None and 0 < limit < len(cases):
        indices = np.linspace(0, len(cases) - 1, num=limit, dtype=int)
        cases = [cases[int(index)] for index in indices]
    return cases


def evaluate_separation(
    cases: Sequence[SeparationCase],
    extractor: Callable[[SeparationCase], Sequence[np.ndarray]],
    *,
    sample_rate: int = 16000,
    compute_audio_metrics: bool = True,
) -> SeparationReport:
    results = []
    for case in cases:
        mixture = load_audio(case.mixture, target_rate=sample_rate).samples
        references = [
            load_audio(path, target_rate=sample_rate).samples
            for path in case.references
        ]
        estimates = [np.asarray(item, dtype=np.float32) for item in extractor(case)]
        system, baseline, improvement, pesq, stoi, assignment = permutation_metrics(
            mixture,
            estimates,
            references,
            sample_rate=sample_rate,
            compute_audio_metrics=compute_audio_metrics,
        )
        cross_talk = projection_cross_talk_db(estimates, references, assignment)
        cross_talk_values = [value for value in cross_talk if value is not None]
        results.append(
            SeparationCaseResult(
                case_id=case.case_id,
                reference_count=len(references),
                estimate_count=len(estimates),
                si_sdr=system,
                baseline_si_sdr=baseline,
                si_sdri=improvement,
                pesq=pesq,
                stoi=stoi,
                assignment=assignment,
                cross_talk_db=(
                    float(np.mean(cross_talk_values)) if cross_talk_values else None
                ),
                max_cross_talk_db=(
                    float(max(cross_talk_values)) if cross_talk_values else None
                ),
            )
        )
    pesq_values = [item.pesq for item in results if item.pesq is not None]
    stoi_values = [item.stoi for item in results if item.stoi is not None]
    cross_talk_means = [
        item.cross_talk_db for item in results if item.cross_talk_db is not None
    ]
    cross_talk_worst = [
        item.max_cross_talk_db
        for item in results
        if item.max_cross_talk_db is not None
    ]
    return SeparationReport(
        cases=tuple(results),
        mean_si_sdr=float(np.mean([item.si_sdr for item in results])),
        mean_baseline_si_sdr=float(np.mean([item.baseline_si_sdr for item in results])),
        mean_si_sdri=float(np.mean([item.si_sdri for item in results])),
        mean_pesq=float(np.mean(pesq_values)) if pesq_values else None,
        mean_stoi=float(np.mean(stoi_values)) if stoi_values else None,
        mean_cross_talk_db=(
            float(np.mean(cross_talk_means)) if cross_talk_means else None
        ),
        worst_cross_talk_db=(
            float(max(cross_talk_worst)) if cross_talk_worst else None
        ),
    )


def min_dcf(
    scores: Iterable[float],
    labels: Iterable[bool],
    *,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> tuple[float, float]:
    score_array = np.asarray(list(scores), dtype=np.float64)
    label_array = np.asarray([bool(item) for item in labels], dtype=bool)
    positives = int(np.sum(label_array))
    negatives = int(len(label_array) - positives)
    if positives == 0 or negatives == 0:
        raise CalibrationError("minDCF 至少需要同人和不同人两类 trial")
    candidates = np.unique(score_array)
    thresholds = np.concatenate(
        (
            [float(np.max(candidates) + 1.0)],
            candidates,
            [float(np.min(candidates) - 1.0)],
        )
    )
    best_cost = math.inf
    best_threshold = float(thresholds[0])
    for threshold in thresholds:
        accepted = score_array >= threshold
        miss_rate = float(np.sum(~accepted & label_array) / positives)
        false_alarm_rate = float(np.sum(accepted & ~label_array) / negatives)
        cost = (
            c_miss * p_target * miss_rate + c_fa * (1.0 - p_target) * false_alarm_rate
        ) / p_target
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
    return float(best_cost), best_threshold


def load_trial_list(
    path: Path | str,
    *,
    dataset_root: Path | str | None = None,
    limit: int | None = None,
) -> list[SpeakerTrial]:
    """Load CSV/JSONL or VoxCeleb `file1 file2 label` trial lists."""
    source = Path(path)
    root = Path(dataset_root) if dataset_root is not None else None
    trials = []
    text = source.read_text(encoding="utf-8")
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    jsonl = source.suffix.lower() == ".jsonl"
    csv_header = source.suffix.lower() == ".csv"
    for index, line in enumerate(lines):
        if jsonl:
            row = json.loads(line)
            left, right = row["left"], row["right"]
            same = str(row["same"]).casefold() in {"1", "true", "yes", "target", "same"}
        elif csv_header:
            parts = [item.strip() for item in line.split(",")]
            if index == 0 and parts[0].casefold() in {"left", "a", "file1"}:
                continue
            left, right, label = parts[:3]
            same = label.strip("\"'").casefold() in {
                "1",
                "true",
                "yes",
                "target",
                "same",
            }
        else:
            parts = line.split()
            if len(parts) < 3:
                continue
            if parts[0] in {"0", "1"}:
                label, left, right = parts[:3]
            else:
                left, right, label = parts[:3]
            same = label in {"1", "true", "target"}
        left_path = Path(left)
        right_path = Path(right)
        if root is not None:
            if not left_path.is_absolute():
                left_path = root / left_path
            if not right_path.is_absolute():
                right_path = root / right_path
        trials.append(SpeakerTrial(left=left_path, right=right_path, same=same))
        if limit is not None and len(trials) >= limit:
            break
    if not trials:
        raise ValueError("trial 列表为空")
    return trials


def evaluate_speaker_trials(
    trials: Sequence[SpeakerTrial],
    scorer: Callable[[Path, Path], float],
    *,
    p_target: float = 0.01,
) -> SpeakerEvaluationReport:
    scored = []
    for trial in trials:
        score = float(scorer(trial.left, trial.right))
        scored.append(
            SpeakerTrialScore(
                left=str(trial.left),
                right=str(trial.right),
                same=trial.same,
                score=score,
            )
        )
    scores = [item.score for item in scored]
    labels = [item.same for item in scored]
    calibration = compute_calibration(scores, labels, target_far=0.01)
    dcf, dcf_threshold = min_dcf(scores, labels, p_target=p_target)
    return SpeakerEvaluationReport(
        trials=tuple(scored),
        pairs=calibration.pairs,
        positives=calibration.positives,
        negatives=calibration.negatives,
        eer=calibration.eer,
        eer_threshold=calibration.eer_threshold,
        auc=calibration.auc,
        min_dcf=dcf,
        min_dcf_threshold=dcf_threshold,
        p_target=p_target,
    )


def parse_rttm(path: Path | str) -> list[DiarizationTurn]:
    turns = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        parts = raw.split()
        if len(parts) < 8 or parts[0].upper() != "SPEAKER":
            continue
        start = float(parts[3])
        duration = float(parts[4])
        speaker = parts[7]
        if duration > 0:
            turns.append(
                DiarizationTurn(start=start, end=start + duration, speaker=speaker)
            )
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker))


def timeline_to_turns(project: dict[str, Any]) -> list[DiarizationTurn]:
    turns = []
    for track in project.get("tracks", []):
        if track.get("kind") != "speech":
            continue
        speaker = str(track.get("track_id"))
        for clip in track.get("clips", []):
            start = float(clip["start_ms"]) / 1000.0
            end = float(clip["end_ms"]) / 1000.0
            if end > start:
                turns.append(DiarizationTurn(start=start, end=end, speaker=speaker))
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker))


def diarization_metrics(
    reference: Sequence[DiarizationTurn],
    hypothesis: Sequence[DiarizationTurn],
    *,
    step: float = 0.01,
    collar: float = 0.0,
    ignore_overlap: bool = False,
    ignored_intervals: Sequence[tuple[float, float]] = (),
) -> DiarizationMetrics:
    """Score frame centers; ``collar`` is the excluded radius around each boundary.

    JER averages over reference speakers active on scored frames. With no scored
    reference speaker, JER is 1 for scored system speech and 0 otherwise.
    Speaker counts describe the inputs before exclusions. ``track_purity``
    averages each output track's best single-reference overlap, while
    ``track_completeness`` averages each reference speaker's best single-track
    overlap; together they expose merged and split anonymous speakers.
    """
    if step <= 0 or collar < 0:
        raise ValueError("step 必须为正数，collar 不能为负")
    raw_ignored = [
        (max(0.0, float(start)), float(end)) for start, end in ignored_intervals
    ]
    if any(end < start for start, end in raw_ignored):
        raise ValueError("ignored_intervals 不能包含负区间")
    ignored = [
        (start, end) for start, end in raw_ignored if end > start
    ]
    max_end = max(
        [0.0] + [turn.end for turn in reference] + [turn.end for turn in hypothesis]
    )
    if max_end <= 0:
        return DiarizationMetrics(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            collar,
            step,
            speaker_count_error=0,
            speaker_count_exact=True,
            track_purity=1.0,
            track_completeness=1.0,
        )
    frame_count = math.ceil(max_end / step)
    centers = (np.arange(frame_count, dtype=np.float64) + 0.5) * step

    def times(turns: Sequence[DiarizationTurn]) -> np.ndarray:
        endpoints = [(turn.start, turn.end) for turn in turns]
        return np.asarray(endpoints, dtype=np.float64).reshape(-1, 2)

    ref_times = times(reference)
    ref_bounds = centers.searchsorted(ref_times)
    hyp_bounds = centers.searchsorted(times(hypothesis))
    collar_times = ref_times.ravel() if collar > 0 else np.empty(0)
    collar_starts = centers.searchsorted(collar_times - collar)
    collar_ends = centers.searchsorted(collar_times + collar, side="right")
    ignored_times = (
        np.asarray(ignored, dtype=np.float64).reshape(-1, 2)
        if ignored
        else np.empty((0, 2), dtype=np.float64)
    )
    ignored_bounds = centers.searchsorted(ignored_times)
    edges = np.unique(
        np.concatenate(
            (
                [0, frame_count],
                ref_bounds.ravel(),
                hyp_bounds.ravel(),
                collar_starts,
                collar_ends,
                ignored_bounds.ravel(),
            )
        )
    )
    weights = np.diff(edges)

    def activity(turns: Sequence[DiarizationTurn], bounds: np.ndarray) -> np.ndarray:
        speakers = sorted({turn.speaker for turn in turns})
        indices = {speaker: index for index, speaker in enumerate(speakers)}
        active = np.zeros((len(speakers), weights.size), dtype=bool)
        for turn, (start, end) in zip(turns, edges.searchsorted(bounds)):
            active[indices[turn.speaker], start:end] = True
        return active

    ref_active = activity(reference, ref_bounds)
    hyp_active = activity(hypothesis, hyp_bounds)
    ref_count = ref_active.sum(axis=0)
    hyp_count = hyp_active.sum(axis=0)
    collar_ranges = zip(
        edges.searchsorted(collar_starts), edges.searchsorted(collar_ends)
    )
    for start, end in collar_ranges:
        weights[start:end] = 0
    ignored_ranges = zip(
        edges.searchsorted(ignored_bounds[:, 0]),
        edges.searchsorted(ignored_bounds[:, 1]),
    )
    for start, end in ignored_ranges:
        weights[start:end] = 0
    if ignore_overlap:
        weights[ref_count > 1] = 0

    ref_weighted = ref_active * weights
    overlap = ref_weighted @ hyp_active.T
    ref_durations = ref_weighted.sum(axis=1)
    hyp_durations = hyp_active @ weights
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    matched_units = overlap[rows, cols].sum()
    missed_units = np.maximum(ref_count - hyp_count, 0) @ weights
    false_alarm_units = np.maximum(hyp_count - ref_count, 0) @ weights
    confusion_units = np.minimum(ref_count, hyp_count) @ weights - matched_units
    denominator = max(1, int(ref_durations.sum()))
    der = (missed_units + false_alarm_units + confusion_units) / denominator
    miss_rate = missed_units / denominator
    false_alarm_rate = false_alarm_units / denominator
    confusion_rate = confusion_units / denominator

    scored_refs = ref_durations > 0
    if scored_refs.any():
        intersection = overlap[scored_refs]
        union = ref_durations[scored_refs, None] + hyp_durations - intersection
        jaccard = intersection / union
        rows, cols = linear_sum_assignment(jaccard, maximize=True)
        jer = 1.0 - jaccard[rows, cols].sum() / np.count_nonzero(scored_refs)
    else:
        jer = float(hyp_durations.any())

    reference_count = ref_active.shape[0]
    hypothesis_count = hyp_active.shape[0]
    speaker_count_error = abs(reference_count - hypothesis_count)
    speaker_count_exact = speaker_count_error == 0
    active_reference = ref_durations > 0
    active_hypothesis = hyp_durations > 0
    if active_reference.any() and active_hypothesis.any():
        track_purity = float(
            np.mean(
                [
                    float(np.max(overlap[:, index])) / hyp_durations[index]
                    for index in np.flatnonzero(active_hypothesis)
                ]
            )
        )
        track_completeness = float(
            np.mean(
                [
                    float(np.max(overlap[index, :])) / ref_durations[index]
                    for index in np.flatnonzero(active_reference)
                ]
            )
        )
    elif not active_reference.any() and not active_hypothesis.any():
        track_purity = 1.0
        track_completeness = 1.0
    else:
        track_purity = 0.0
        track_completeness = 0.0

    return DiarizationMetrics(
        der=float(der),
        jer=float(jer),
        miss_rate=float(miss_rate),
        false_alarm_rate=float(false_alarm_rate),
        confusion_rate=float(confusion_rate),
        reference_speaker_count=reference_count,
        hypothesis_speaker_count=hypothesis_count,
        collar=float(collar),
        step=float(step),
        speaker_count_error=speaker_count_error,
        speaker_count_exact=speaker_count_exact,
        track_purity=track_purity,
        track_completeness=track_completeness,
    )


def mix_at_snr(
    source: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mixture, scaled_second_source)`` without changing target duration."""
    first = np.asarray(source, dtype=np.float64).reshape(-1)
    second = np.asarray(noise, dtype=np.float64).reshape(-1)
    length = min(len(first), len(second))
    if length == 0:
        raise ValueError("无法混合空音频")
    first = first[:length]
    second = second[:length]
    first_power = float(np.mean(first**2))
    second_power = float(np.mean(second**2))
    if second_power <= 1e-14:
        raise ValueError("第二段音频能量为零")
    scale = math.sqrt(first_power / (second_power * (10.0 ** (snr_db / 10.0))))
    scaled = second * scale
    return (first + scaled).astype(np.float32), scaled.astype(np.float32)


_ROOM_RESPONSE_SUFFIXES = {".wav", ".flac", ".ogg"}


def discover_room_responses(directory: Path | str) -> tuple[Path, ...]:
    """Return supported room impulse responses in deterministic filename order."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise ValueError(f"房间响应目录不存在：{root}")
    paths = tuple(
        sorted(
            (
                item
                for item in root.iterdir()
                if item.is_file() and item.suffix.casefold() in _ROOM_RESPONSE_SUFFIXES
            ),
            key=lambda item: item.name,
        )
    )
    if not paths:
        raise ValueError(f"房间响应目录没有 WAV/FLAC/OGG 文件：{root}")
    return paths


def load_room_response(
    path: Path | str,
    *,
    sample_rate: int = 16000,
    channel: int = 0,
) -> np.ndarray:
    """Load one RIR channel at unit RMS for reproducible reverberation tests.

    Multi-channel RIRs are not downmixed: the selected channel represents one
    microphone. Resampling uses polyphase filtering, matching BVR's audio path.
    """
    source = Path(path).expanduser()
    if sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    try:
        data, source_rate = sf.read(source, dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioLoadError(f"无法解码房间响应：{source}") from exc
    if data.shape[0] == 0:
        raise ValueError(f"房间响应为空：{source}")
    if channel < 0 or channel >= data.shape[1]:
        raise ValueError(
            f"房间响应声道 {channel} 超出范围（共 {data.shape[1]} 个声道）"
        )
    response = np.asarray(data[:, channel], dtype=np.float64)
    if not np.all(np.isfinite(response)):
        raise ValueError(f"房间响应包含非有限值：{source}")
    response -= float(np.mean(response))
    if source_rate != sample_rate:
        divisor = math.gcd(int(source_rate), int(sample_rate))
        response = np.asarray(
            resample_poly(
                response,
                int(sample_rate) // divisor,
                int(source_rate) // divisor,
            ),
            dtype=np.float64,
        )
    rms = float(np.sqrt(np.mean(np.square(response))))
    if rms <= 1e-8:
        raise ValueError(f"房间响应能量为零：{source}")
    return np.ascontiguousarray(response / rms, dtype=np.float32)


def apply_room_response(samples: np.ndarray, room_response: np.ndarray) -> np.ndarray:
    """Convolve mono audio with an RIR, retaining the full reverberation tail."""
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    response = np.asarray(room_response, dtype=np.float64).reshape(-1)
    if len(audio) == 0 or len(response) == 0:
        raise ValueError("音频和房间响应都不能为空")
    if not np.all(np.isfinite(audio)) or not np.all(np.isfinite(response)):
        raise ValueError("音频和房间响应都必须只包含有限值")
    if float(np.dot(response, response)) <= 1e-12:
        raise ValueError("房间响应能量为零")
    wet = fftconvolve(audio, response, mode="full")
    return np.ascontiguousarray(wet, dtype=np.float32)
