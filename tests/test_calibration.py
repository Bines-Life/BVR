"""校验 `compute_calibration` 的 AUC、EER 与目标误报率阈值计算喵。"""

from __future__ import annotations

import pytest

from bvr.calibration import compute_calibration
from bvr.errors import CalibrationError


def test_perfect_separation_has_auc_one_and_zero_eer() -> None:
    """正负样本分数完全分开时，AUC 应为 1、EER 为 0，阈值落在 0.8 附近。"""
    report = compute_calibration([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert report.auc == pytest.approx(1.0)
    assert report.eer == pytest.approx(0.0)
    assert report.threshold_at_target_far == pytest.approx(0.8)
    assert report.tar_at_target_far == pytest.approx(1.0)


def test_overlapping_scores_produce_a_finite_eer() -> None:
    """正负分数互相交叠时，EER 仍要落在 0～1 之间，AUC 在 0.5～1 之间。"""
    report = compute_calibration([0.8, 0.6, 0.55, 0.5], [True, False, True, False])
    assert 0.0 <= report.eer <= 1.0
    assert 0.5 < report.auc < 1.0


def test_calibration_requires_both_classes() -> None:
    """只给正样本或者空输入，是算不出校准曲线的，必须抛 `CalibrationError` 喵。"""
    with pytest.raises(CalibrationError):
        compute_calibration([0.9, 0.8], [True, True])
    with pytest.raises(CalibrationError):
        compute_calibration([], [])
