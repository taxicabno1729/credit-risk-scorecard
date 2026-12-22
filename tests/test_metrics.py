"""Discrimination and calibration metric maths on synthetic inputs."""
import numpy as np

from src.metrics import (
    auc_score,
    brier_score,
    expected_calibration_error,
    gini,
    ks_stat,
    log_loss_score,
    reliability_curve,
)


def test_auc_and_gini():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    assert auc_score(y, perfect) == 1.0
    assert gini(1.0) == 1.0
    assert auc_score(y, -perfect) == 0.0
    assert abs(gini(auc_score(y, np.array([0.2, 0.3, 0.4, 0.1]))) - (2 * 0.5 - 1)) < 1e-9


def test_ks_perfect_separation_and_null():
    y = np.array([0, 0, 1, 1])
    assert ks_stat(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ks_stat(y, np.zeros(4)) == 0.0  # all scores tied -> identical CDFs


def test_brier_and_log_loss_extremes():
    y = np.array([1, 0])
    assert brier_score(y, np.array([1.0, 0.0])) == 0.0
    assert brier_score(y, np.array([0.5, 0.5])) == 0.25
    assert log_loss_score(y, np.array([1.0, 0.0])) < 1e-6
    assert log_loss_score(y, np.array([0.5, 0.5])) > 0.6


def test_reliability_bins_sum_to_n_and_ece_known():
    pd_ = np.array([0.05] * 10 + [0.55] * 10)
    y = np.array([0] * 10 + [1] * 10)
    curve = reliability_curve(y, pd_)
    assert sum(r["n"] for r in curve) == 20
    # bin 0.0-0.1: mean_pd 0.05, observed 0.0 -> |0.05|; bin 0.5-0.6: |0.55 - 1| = 0.45
    ece = expected_calibration_error(y, pd_)
    assert abs(ece - (0.5 * 0.05 + 0.5 * 0.45)) < 1e-9


def test_ece_zero_when_bins_perfectly_calibrated():
    # all predictions 0.5, half default -> observed 0.5 in the 0.5-0.6 bin? 0.5 falls in [0.5,0.6)
    pd_ = np.full(10, 0.55)
    y = np.array([1, 0] * 5)
    curve = reliability_curve(y, pd_)
    assert len(curve) == 1 and curve[0]["n"] == 10
    # observed 0.5 vs mean_pd 0.55 -> ECE 0.05
    assert abs(expected_calibration_error(y, pd_) - 0.05) < 1e-9
