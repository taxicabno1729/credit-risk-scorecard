"""Logistic scorecard on WoE features, scaled to points.

Scaling (standard credit-scorecard convention):
    factor = PDO / ln(2)
    offset = BASE_SCORE - factor * ln(BASE_ODDS_GOOD)
    score  = offset + factor * ln(odds_good)
           = offset - factor * logit(PD)
    points(feature, bin) = -factor * beta_feature * WoE(bin)
    base_points          = offset - factor * intercept
Higher score => lower PD (better credit).

Constants: base score 600 at 50:1 good:bad odds, PDO 50 (doubling the odds adds
50 points) — round numbers, stated as assumptions rather than fitted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.binning import bin_values

BASE_SCORE = 600.0
BASE_ODDS_GOOD = 50.0
PDO = 50.0


def scale_params(
    base_score: float = BASE_SCORE,
    base_odds_good: float = BASE_ODDS_GOOD,
    pdo: float = PDO,
) -> dict:
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds_good)
    return {
        "base_score": base_score,
        "base_odds_good": base_odds_good,
        "pdo": pdo,
        "factor": round(float(factor), 6),
        "offset": round(float(offset), 6),
    }


def fit_scorecard(x_train: pd.DataFrame, y_train, features: list[str]) -> dict:
    """Unregularised logistic regression on WoE columns."""
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    model.fit(x_train[features].to_numpy(dtype=float), y_train)
    return {
        "model": model,
        "intercept": float(model.intercept_[0]),
        "coefficients": {
            f: round(float(c), 6) for f, c in zip(features, model.coef_[0])
        },
        "converged": bool(model.n_iter_[0] < 2000),
    }


def build_points(specs: dict[str, dict], card: dict, features: list[str]) -> dict:
    """Translate coefficients to point tables per feature/bin."""
    sp = scale_params()
    factor = sp["factor"]
    points = {}
    for f in features:
        beta = card["coefficients"][f]
        points[f] = {
            b: round(float(-factor * beta * w), 4)
            for b, w in specs[f]["woe"].items()
        }
    return {
        **sp,
        "base_points": round(float(sp["offset"] - factor * card["intercept"]), 4),
        "parameter_points": points,
    }


def score_frame(df: pd.DataFrame, specs: dict[str, dict], points: dict, features: list[str]) -> np.ndarray:
    """Score = base_points + sum of per-feature points for the row's bins."""
    total = np.full(len(df), points["base_points"], dtype=float)
    for f in features:
        labels = bin_values(df[f], specs[f])
        table = points["parameter_points"][f]
        total += labels.map(lambda b: float(table.get(b, 0.0))).to_numpy(dtype=float)
    return total


def pd_from_score(score: np.ndarray, points: dict) -> np.ndarray:
    """Invert the scaling: score = offset + factor * ln(P(good)/P(bad))."""
    odds_good = np.exp((np.asarray(score, dtype=float) - points["offset"]) / points["factor"])
    return 1.0 / (1.0 + odds_good)
