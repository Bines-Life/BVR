"""说话人 trial 数据加载与 EER / minDCF 评测喵。"""

from __future__ import annotations

import csv
import json
import math
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from decimal import Decimal, InvalidOperation
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

from .._audio_clock import integer
from .._paths import io_path, raw_path
from ..calibration import (
    _NEGATIVE,
    _POSITIVE,
    TrialLabel,
    _number,
    _same_speaker,
    _score_pairs,
    compute_calibration,
)
from ..errors import CalibrationError
from .models import (
    SpeakerEvaluationReport,
    SpeakerTrial,
    SpeakerTrialScore,
)


def _prior(value: float) -> float:
    prior = _number(value, "p_target")
    if not 0.0 < prior <= 1.0 or value > 1.0:
        raise CalibrationError("p_target 必须大于 0 且不超过 1")
    if prior == 1.0 and value != 1:
        raise CalibrationError("p_target 与 1 的差小于双精度范围")
    return prior


def min_dcf(
    scores: Iterable[float],
    labels: Iterable[TrialLabel],
    *,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> tuple[float, float]:
    """在给定分数上扫阈值，返回归一化后的 minDCF 及对应的 `(best_cost, best_threshold)` 喵。

    分数越高越倾向同人；`p_target` 是先验同人概率，`c_miss`/`c_fa` 分别是漏判和误判代价。
    样本必须同时包含同人和不同人两类，否则抛 `CalibrationError`。
    """
    p_target = _prior(p_target)
    c_miss = _number(c_miss, "c_miss")
    c_fa = _number(c_fa, "c_fa")
    if c_miss < 0 or c_fa < 0:
        raise CalibrationError("c_miss 和 c_fa 必须非负")
    score_array, label_array, positives, negatives = _score_pairs(scores, labels)
    # 在旧公式的乘法顺序下，最小非零错误率也不能被舍入成零代价。
    miss_weight = c_miss * p_target
    false_alarm_weight = c_fa * (1.0 - p_target)
    if (c_miss > 0 and miss_weight * (1.0 / positives) == 0.0) or (
        c_fa > 0 and p_target < 1.0 and false_alarm_weight * (1.0 / negatives) == 0.0
    ):
        raise CalibrationError("minDCF 代价过小，无法表示非零错误率")
    candidates = np.unique(score_array)
    # 在最高分之上和最低分之下各加一个端点，覆盖“全拒”和“全收”两种阈值
    thresholds = np.concatenate(
        (
            [float(np.max(candidates) + 1.0)],
            candidates,
            [float(np.min(candidates) - 1.0)],
        )
    )
    if thresholds[0] <= candidates[-1]:
        raise CalibrationError("分数过大，minDCF 无法表示全拒阈值")
    best_cost = math.inf
    best_threshold = float(thresholds[0])
    for threshold in thresholds:
        accepted = score_array >= threshold
        miss_rate = float(np.sum(~accepted & label_array) / positives)
        false_alarm_rate = float(np.sum(accepted & ~label_array) / negatives)
        # 除以 p_target 做归一化，这就是常说的 normalized minDCF
        cost = (
            miss_weight * miss_rate + false_alarm_weight * false_alarm_rate
        ) / p_target
        if not math.isfinite(cost):
            raise CalibrationError("minDCF 归一化代价超出有限数范围")
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
    return float(best_cost), best_threshold


def _json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON 字段重复")
    return result


def _trial_path(value: object, root: Path | None) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("音频路径必须是非空字符串且不能含 NUL")
    if os.path.basename(value) in ("", ".", ".."):
        raise ValueError("音频路径须指向文件")
    value.encode("utf-8")
    path = raw_path(value)
    return root / path if root is not None and not path.is_absolute() else path


def _csv_header(fields: list[str]) -> bool:
    left, right, label = (field.strip().casefold() for field in fields)
    return (left, right) in {
        ("left", "right"),
        ("a", "b"),
        ("file1", "file2"),
        ("file_a", "file_b"),
    } and label in {"label", "same"}


def _trial_row(
    line: str,
    rest: Iterator[tuple[int, str]],
    suffix: str,
    first: bool,
) -> tuple[str, str, object] | None:
    if suffix == ".jsonl":
        # 不能让原文中的 1.0000000000000000001 或 1e-999 在解析时变成二元标签。
        row = json.loads(line, object_pairs_hook=_json_fields, parse_float=Decimal)
        if not isinstance(row, dict) or not {"left", "right", "same"} <= row.keys():
            raise ValueError("JSON 对象须含 left、right 和 same")
        return row["left"], row["right"], row["same"]
    if suffix == ".csv":
        # 从当前记录起读。引号中的逗号、换行和注释字符都属于文件名。
        lines = chain((line,), (text for _, text in rest))
        reader = csv.reader(lines, strict=True)
        fields = next(reader)
        if len(fields) != 3:
            raise ValueError("CSV 记录须为三列")
        if _csv_header(fields):
            if first:
                return None
            raise ValueError("表头只能出现在第一条记录")
        left, right, label = fields
        label = label.strip()
        if len(label) >= 2 and label[0] == label[-1] == "'":
            label = label[1:-1]  # 兼容旧清单的单引号标签。
        return left, right, label
    fields = line.split()
    if len(fields) != 3:
        raise ValueError("空白分隔的记录须为三列")
    a, b, c = fields
    if a in ("0", "1"):
        if c.casefold() in _POSITIVE or c.casefold() in _NEGATIVE:
            raise ValueError("首尾均可能是标签，请改用 CSV 明确列顺序")
        return b, c, a
    return a, b, c


def load_trial_list(
    path: Path | str,
    *,
    dataset_root: Path | str | None = None,
    limit: int | None = None,
) -> list[SpeakerTrial]:
    """读取 CSV、JSONL 或空白分隔的说话人评测清单。

    空白分隔时标签在末列，另支持以 0 或 1 开头的 VoxCeleb 格式。
    空行和注释不计入 limit。格式错误时报告起始行号，不跳过坏记录。
    """
    if limit is not None:
        limit = integer(limit, "limit")
        if limit < 1:
            raise ValueError("limit 必须是正整数")
    source = io_path(raw_path(path))
    root = raw_path(dataset_root) if dataset_root is not None else None
    suffix = source.suffix.lower()
    trials = []
    first = True
    with source.open(encoding="utf-8-sig", newline="") as stream:
        lines = enumerate(stream, 1)
        for number, line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row = _trial_row(line, lines, suffix, first)
                first = False
                if row is None:
                    continue
                left, right, label = row
                trial = SpeakerTrial(
                    left=_trial_path(left, root),
                    right=_trial_path(right, root),
                    same=_same_speaker(label),
                )
            except (CalibrationError, ValueError, csv.Error, InvalidOperation) as exc:
                raise ValueError(f"trial 第 {number} 行格式无效（{exc}）") from exc
            trials.append(trial)
            if limit is not None and len(trials) == limit:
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
    p_target = _prior(p_target)
    pairs = [(item.left, item.right, _same_speaker(item.same)) for item in trials]
    scored = []
    for left, right, same in pairs:
        score = _number(scorer(left, right), "相似度分数")
        scored.append(
            SpeakerTrialScore(
                left=str(left),
                right=str(right),
                same=same,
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
