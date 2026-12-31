"""基于带标签的同人/不同人样本对做阈值校准喵。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal
from numbers import Real

import numpy as np

from ._audio_clock import finite_real
from .errors import CalibrationError
from .types import CalibrationReport

TrialLabel = bool | int | float | Decimal | str | np.bool_ | np.integer | np.floating

_POSITIVE = frozenset({"1", "true", "yes", "same", "target"})
_NEGATIVE = frozenset({"0", "false", "no", "different", "nontarget", "non-target"})


def _same_speaker(value: object) -> bool:
    """只识别明确的二元标签，不能用字符串、容器的真值推断说话人。"""
    if type(value) is bool or type(value) is np.bool_:
        return bool(value)
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in _POSITIVE:
            return True
        if text in _NEGATIVE:
            return False
    elif (isinstance(value, Real) and not isinstance(value, np.timedelta64)) or (
        isinstance(value, Decimal) and value.is_finite()
    ):
        # 先比较原值，防止长精度浮点数转 float 后被舍入为 0 或 1。
        if value == 0:
            return False
        if value == 1:
            return True
    raise CalibrationError("同人标签必须是明确的同人或不同人标记")


def _number(value: object, name: str) -> float:
    try:
        number = finite_real(value, name)
    except ValueError as exc:
        raise CalibrationError(str(exc)) from exc
    if number == 0.0 and value != 0:
        raise CalibrationError(f"{name} 的非零值小于双精度范围")
    return number


def _target_far(value: float) -> float:
    target = _number(value, "target_far")
    if not 0.0 <= value <= 1.0:
        raise CalibrationError("target_far 必须在 0 到 1 之间")
    return target


def _score_pairs(
    scores: Iterable[float], labels: Iterable[TrialLabel]
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """逐项校验，避免二维数组在后面的阈值比较中发生广播。"""
    for data in (scores, labels):
        if isinstance(data, (str, bytes, bytearray, Mapping)) or (
            isinstance(data, memoryview) and data.ndim != 1
        ):
            raise CalibrationError("scores 与 labels 必须是一维序列")
    try:
        score_items, label_items = iter(scores), iter(labels)
    except TypeError as exc:
        raise CalibrationError("scores 与 labels 必须是一维序列") from exc
    score_array = np.asarray(
        [_number(v, "相似度分数") for v in score_items], dtype=np.float64
    )
    label_array = np.asarray([_same_speaker(v) for v in label_items], dtype=bool)
    if len(score_array) != len(label_array) or len(score_array) == 0:
        raise CalibrationError("scores 与 labels 必须等长且不能为空")
    positives = int(np.sum(label_array))
    negatives = len(label_array) - positives
    if positives == 0 or negatives == 0:
        raise CalibrationError("校准至少需要同人和不同人两类样本")
    return score_array, label_array, positives, negatives


def compute_calibration(
    scores: Iterable[float],
    labels: Iterable[TrialLabel],
    *,
    target_far: float = 0.01,
) -> CalibrationReport:
    """由分数与真假标签计算 EER、AUC 以及目标误接受率下的阈值。

    ``scores`` 与 ``labels`` 一一对应，``True`` 表示同人样本对。返回的
    :class:`CalibrationReport` 里包含 EER 及对应阈值、Mann-Whitney AUC，
    以及在 ``target_far`` 约束下能拿到的最高 TAR 阈值喵。
    """
    target_far = _target_far(target_far)
    score_array, label_array, positives, negatives = _score_pairs(scores, labels)

    # 候选阈值取所有出现过的分数，从高到低扫描；判定规则是 >= 阈值即接受。
    thresholds = np.unique(score_array)[::-1]
    rows = []
    for threshold in thresholds:
        accepted = score_array >= threshold
        true_positive = int(np.sum(accepted & label_array))
        false_positive = int(np.sum(accepted & ~label_array))
        tar = true_positive / positives
        far = false_positive / negatives
        rows.append((float(threshold), tar, far, 1.0 - tar))

    # EER 取 FAR 与 FRR 最接近的那个工作点，再对两者取平均。
    eer_index = min(
        range(len(rows)), key=lambda index: abs(rows[index][2] - rows[index][3])
    )
    eer_threshold, _, eer_far, eer_frr = rows[eer_index]
    eer = float((eer_far + eer_frr) / 2.0)

    # Mann-Whitney AUC，并列分数取平均秩次喵。
    order = np.argsort(score_array, kind="mergesort")
    ranks = np.empty(len(score_array), dtype=np.float64)
    sorted_scores = score_array[order]
    cursor = 0
    while cursor < len(sorted_scores):
        end = cursor + 1
        # 找出这组并列分数的右边界，秩次取整段的中点。
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[cursor]:
            end += 1
        ranks[order[cursor:end]] = (cursor + 1 + end) / 2.0
        cursor = end
    rank_sum = float(np.sum(ranks[label_array]))
    auc = (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    auc = float(np.clip(auc, 0.0, 1.0))

    # 在满足 FAR <= target_far 的候选里，优先 TAR 高、其次 FAR 低、再其次阈值高。
    eligible = [row for row in rows if row[2] <= target_far + 1e-15]
    if eligible:
        chosen = max(eligible, key=lambda row: (row[1], -row[2], row[0]))
        threshold_at_far, tar_at_far = chosen[0], chosen[1]
    else:
        # 没有候选能满足目标 FAR 时返回 None，别硬塞一个假阈值呢。
        threshold_at_far, tar_at_far = None, None

    return CalibrationReport(
        pairs=len(score_array),
        positives=positives,
        negatives=negatives,
        eer=eer,
        eer_threshold=float(eer_threshold),
        auc=auc,
        target_far=float(target_far),
        threshold_at_target_far=threshold_at_far,
        tar_at_target_far=tar_at_far,
    )
