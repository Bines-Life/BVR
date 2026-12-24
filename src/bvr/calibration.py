"""基于带标签的同人/不同人样本对做阈值校准喵。"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .errors import CalibrationError
from .types import CalibrationReport


def compute_calibration(
    scores: Iterable[float],
    labels: Iterable[bool],
    *,
    target_far: float = 0.01,
) -> CalibrationReport:
    """由分数与真假标签计算 EER、AUC 以及目标误接受率下的阈值。

    ``scores`` 与 ``labels`` 一一对应，``True`` 表示同人样本对。返回的
    :class:`CalibrationReport` 里包含 EER 及对应阈值、Mann-Whitney AUC，
    以及在 ``target_far`` 约束下能拿到的最高 TAR 阈值喵。
    """
    score_array = np.asarray(list(scores), dtype=np.float64)
    label_array = np.asarray([bool(item) for item in labels], dtype=bool)
    # 样本对必须一一对应且非空，否则后面的比率全是除零。
    if len(score_array) != len(label_array) or len(score_array) == 0:
        raise CalibrationError("scores 与 labels 必须等长且不能为空")
    if not np.all(np.isfinite(score_array)):
        raise CalibrationError("相似度分数必须为有限数")
    positives = int(np.sum(label_array))
    negatives = int(len(label_array) - positives)
    if positives == 0 or negatives == 0:
        raise CalibrationError("校准至少需要同人和不同人两类样本")
    if not 0.0 <= target_far <= 1.0:
        raise CalibrationError("target_far 必须在 0 到 1 之间")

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
