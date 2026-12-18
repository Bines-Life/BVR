"""Speaker-trial data loading and EER/minDCF evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from ..calibration import compute_calibration
from ..errors import CalibrationError
from .models import (
    SpeakerEvaluationReport,
    SpeakerTrial,
    SpeakerTrialScore,
)


def min_dcf(
    scores: Iterable[float],
    labels: Iterable[bool],
    *,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> tuple[float, float]:
    score_array: np.ndarray = np.asarray(list(scores), dtype=np.float64)
    label_array: np.ndarray = np.asarray([bool(item) for item in labels], dtype=bool)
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
    text = source.read_text(encoding="utf-8-sig")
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
