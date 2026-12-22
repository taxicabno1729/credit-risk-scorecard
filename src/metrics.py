"""Discrimination and calibration metrics for PD models."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def auc_score(labels: np.ndarray, risk: np.ndarray) -> float:
    """ROC-AUC for ranking observed defaults against a risk score (higher = riskier)."""
    return float(roc_auc_score(np.asarray(labels, dtype=int), np.asarray(risk, dtype=float)))


def gini(auc: float) -> float:
    return float(2.0 * auc - 1.0)


def ks_stat(labels: np.ndarray, risk: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic between bad and good cumulative risk distributions.

    Evaluated only at distinct score values (after the whole tie group), so tied
    scores cannot inflate the statistic.
    """
    y = np.asarray(labels, dtype=int)
    r = np.asarray(risk, dtype=float)
    order = np.argsort(r, kind="mergesort")
    ys = y[order]
    rs = r[order]
    n_bad = int(ys.sum())
    n_good = int(len(ys) - n_bad)
    if n_bad == 0 or n_good == 0:
        return 0.0
    _, first_idx = np.unique(rs, return_index=True)
    ends = np.r_[first_idx[1:], len(rs)]  # end position of each tie group
    cum_bad = np.cumsum(ys)[ends - 1] / n_bad
    cum_good = (ends - np.cumsum(ys)[ends - 1]) / n_good
    return float(np.max(np.abs(cum_bad - cum_good)))


def brier_score(labels: np.ndarray, pd_: np.ndarray) -> float:
    y = np.asarray(labels, dtype=float)
    p = np.asarray(pd_, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss_score(labels: np.ndarray, pd_: np.ndarray) -> float:
    return float(log_loss(np.asarray(labels, dtype=int), np.clip(pd_, 1e-9, 1 - 1e-9)))


def reliability_curve(labels: np.ndarray, pd_: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Observed default rate vs mean predicted PD in equal-width probability bins."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(pd_, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if not mask.any():
            continue
        out.append(
            {
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "n": int(mask.sum()),
                "mean_pd": round(float(p[mask].mean()), 4),
                "observed_rate": round(float(y[mask].mean()), 4),
            }
        )
    return out


def expected_calibration_error(labels: np.ndarray, pd_: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(labels, dtype=float)
    curve = reliability_curve(y, pd_, n_bins)
    n = len(y)
    if n == 0:
        return 0.0
    return float(sum(row["n"] / n * abs(row["observed_rate"] - row["mean_pd"]) for row in curve))
