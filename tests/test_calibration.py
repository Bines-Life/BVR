from __future__ import annotations

import pytest

from bvr.calibration import compute_calibration
from bvr.errors import CalibrationError


def test_perfect_separation_has_auc_one_and_zero_eer() -> None:
    report = compute_calibration([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert report.auc == pytest.approx(1.0)
    assert report.eer == pytest.approx(0.0)
    assert report.threshold_at_target_far == pytest.approx(0.8)
    assert report.tar_at_target_far == pytest.approx(1.0)


def test_overlapping_scores_produce_a_finite_eer() -> None:
    report = compute_calibration([0.8, 0.6, 0.55, 0.5], [True, False, True, False])
    assert 0.0 <= report.eer <= 1.0
    assert 0.5 < report.auc < 1.0


def test_calibration_requires_both_classes() -> None:
    with pytest.raises(CalibrationError):
        compute_calibration([0.9, 0.8], [True, True])
    with pytest.raises(CalibrationError):
        compute_calibration([], [])
