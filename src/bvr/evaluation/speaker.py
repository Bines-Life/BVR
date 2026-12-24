"""说话人 trial 数据加载与 EER / minDCF 评测喵。"""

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
    """在给定分数上扫阈值，返回归一化后的 minDCF 及对应的 `(best_cost, best_threshold)` 喵。

    分数越高越倾向同人；`p_target` 是先验同人概率，`c_miss`/`c_fa` 分别是漏判和误判代价。
    样本必须同时包含同人和不同人两类，否则抛 `CalibrationError`。
    """
    score_array: np.ndarray = np.asarray(list(scores), dtype=np.float64)
    label_array: np.ndarray = np.asarray([bool(item) for item in labels], dtype=bool)
    positives = int(np.sum(label_array))
    negatives = int(len(label_array) - positives)
    # 只有一类样本时 miss/FA 最优率无意义，直接报错
    if positives == 0 or negatives == 0:
        raise CalibrationError("minDCF 至少需要同人和不同人两类 trial")
    candidates = np.unique(score_array)
    # 在最高分之上和最低分之下各加一个端点，覆盖“全拒”和“全收”两种阈值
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
        # 除以 p_target 做归一化，这就是常说的 normalized minDCF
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
    """读取 CSV / JSONL 或 VoxCeleb 风格的 `file1 file2 label` trial 列表喵。

    相对路径会拼到 `dataset_root` 下（给定时）；空行和 `#` 开头的行跳过，
    `limit` 限制条数，列表为空时抛 `ValueError`。
    """
    source = Path(path)
    root = Path(dataset_root) if dataset_root is not None else None
    trials = []
    text = source.read_text(encoding="utf-8-sig")
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    # 按后缀决定解析方式：.jsonl 走 JSON，.csv 允许带表头，其余按空白分隔
    jsonl = source.suffix.lower() == ".jsonl"
    csv_header = source.suffix.lower() == ".csv"
    for index, line in enumerate(lines):
        if jsonl:
            row = json.loads(line)
            left, right = row["left"], row["right"]
            # 标签写法很杂，统一 casefold 后比对真值集合
            same = str(row["same"]).casefold() in {"1", "true", "yes", "target", "same"}
        elif csv_header:
            parts = [item.strip() for item in line.split(",")]
            # 首行第一列是表头名就跳过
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
            # 兼容 label 在前（VoxCeleb 常见）和 label 在后两种列顺序
            if parts[0] in {"0", "1"}:
                label, left, right = parts[:3]
            else:
                left, right, label = parts[:3]
            same = label in {"1", "true", "target"}
        left_path = Path(left)
        right_path = Path(right)
        if root is not None:
            # 相对路径统一挂到 dataset_root 下，绝对路径原样保留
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
    """对每条 trial 调用 `scorer` 打分，再汇总出 `SpeakerEvaluationReport` 喵。

    EER、AUC、EER 阈值来自 `compute_calibration`，minDCF 单独按 `p_target` 计算。
    """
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
    # 固定 target FAR = 1% 做校准，和 minDCF 用的 p_target 是两回事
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
