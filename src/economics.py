"""Expected-loss economics and approval cut-offs.

Assumptions (constants, not fitted):
- LGD = 45% of EAD (unsecured consumer credit assumption).
- All approved loans are priced at a flat 6% spread over funding for the life
  of the loan (term structure and risk-based pricing ignored).
- EAD = credit_amount (full drawdown; no utilisation modelling).
- Expected profit per loan = spread * EAD - PD * LGD * EAD.
- Realized profit per loan = spread * EAD - default * LGD * EAD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LGD = 0.45
SPREAD_OVER_FUNDING = 0.06
TARGET_APPROVAL_RATES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def loan_economics(df: pd.DataFrame, pd_: np.ndarray) -> pd.DataFrame:
    """Per-loan expected/realized P&L columns aligned to df's index."""
    ead = df["credit_amount"].to_numpy(dtype=float)
    y = df["default"].to_numpy(dtype=int)
    out = pd.DataFrame(
        {
            "ead": ead,
            "pd": np.asarray(pd_, dtype=float),
            "default": y,
        },
        index=df.index,
    )
    out["expected_loss"] = out["pd"] * LGD * out["ead"]
    out["income"] = SPREAD_OVER_FUNDING * out["ead"]
    out["expected_profit"] = out["income"] - out["expected_loss"]
    out["realized_profit"] = out["income"] - out["default"] * LGD * out["ead"]
    return out


def summarize_cohort(econ: pd.DataFrame, mask: np.ndarray) -> dict:
    """Approval rate, bad rate, expected loss and profit for an approved subset."""
    m = np.asarray(mask, dtype=bool)
    n = len(econ)
    k = int(m.sum())
    if k == 0:
        return {
            "approved": 0, "approval_rate": 0.0, "bad_rate": None,
            "avg_pd": None, "ead_total": 0.0, "expected_loss": 0.0,
            "income": 0.0, "expected_profit": 0.0, "realized_profit": 0.0,
        }
    sub = econ.loc[m]
    return {
        "approved": k,
        "approval_rate": round(k / n, 4),
        "bad_rate": round(float(sub["default"].mean()), 4),
        "avg_pd": round(float(sub["pd"].mean()), 4),
        "ead_total": round(float(sub["ead"].sum()), 2),
        "expected_loss": round(float(sub["expected_loss"].sum()), 2),
        "income": round(float(sub["income"].sum()), 2),
        "expected_profit": round(float(sub["expected_profit"].sum()), 2),
        "realized_profit": round(float(sub["realized_profit"].sum()), 2),
    }


def choose_cutoff(train_scores: np.ndarray, train_econ: pd.DataFrame) -> dict:
    """Approve score >= t; pick t maximising total train expected profit.

    Groups by distinct score so ties are never broken inside a score value.
    If no subset has positive expected profit, approve nobody.
    """
    g = (
        pd.DataFrame({"score": np.asarray(train_scores, dtype=float),
                      "ep": train_econ["expected_profit"].to_numpy(dtype=float)})
        .groupby("score", as_index=False)["ep"]
        .sum()
        .sort_values("score")
        .reset_index(drop=True)
    )
    suffix = g["ep"][::-1].cumsum()[::-1].to_numpy(dtype=float)
    best_i = int(np.argmax(suffix))
    if suffix[best_i] <= 0:
        return {"threshold": None, "train_expected_profit": 0.0, "approve_all": False}
    return {
        "threshold": float(g.loc[best_i, "score"]),
        "train_expected_profit": round(float(suffix[best_i]), 2),
    }


def threshold_for_approval_rate(train_scores: np.ndarray, rate: float) -> float | None:
    """Score threshold that approves `rate` of the training population."""
    s = np.asarray(train_scores, dtype=float)
    if rate >= 1.0:
        return None  # approve all
    return float(np.quantile(s, 1.0 - rate))


def band_table(df: pd.DataFrame, scores: np.ndarray, pd_: np.ndarray, n_bands: int = 10) -> list[dict]:
    """Equal-count score bands, band 1 = lowest score (highest risk)."""
    s = np.asarray(scores, dtype=float)
    econ = loan_economics(df, pd_)
    ranks = pd.Series(s).rank(method="first").to_numpy()
    bands = pd.qcut(ranks, q=n_bands, labels=False) + 1
    rows = []
    for b in range(1, n_bands + 1):
        m = bands == b
        if not m.any():
            continue
        cohort = summarize_cohort(econ, m)
        rows.append(
            {
                "band": int(b),
                "score_min": round(float(s[m].min()), 2),
                "score_max": round(float(s[m].max()), 2),
                "n": int(m.sum()),
                "avg_score": round(float(s[m].mean()), 2),
                "avg_pd": cohort["avg_pd"],
                "actual_bad_rate": cohort["bad_rate"],
                "ead_total": cohort["ead_total"],
                "expected_loss": cohort["expected_loss"],
                "income": cohort["income"],
                "expected_profit": cohort["expected_profit"],
                "realized_profit": cohort["realized_profit"],
            }
        )
    return rows


def cutoff_table(
    train_scores: np.ndarray,
    test_df: pd.DataFrame,
    test_scores: np.ndarray,
    test_pd: np.ndarray,
    rates: list[float] | None = None,
) -> list[dict]:
    """Cutoffs targeted to train approval rates, evaluated out of sample."""
    rates = TARGET_APPROVAL_RATES if rates is None else rates
    econ = loan_economics(test_df, test_pd)
    ts = np.asarray(test_scores, dtype=float)
    rows = []
    for r in rates:
        t = threshold_for_approval_rate(train_scores, r)
        mask = np.ones(len(ts), dtype=bool) if t is None else (ts >= t)
        row = {"target_approval_rate": r,
               "threshold": None if t is None else round(t, 2)}
        row.update(summarize_cohort(econ, mask))
        rows.append(row)
    return rows
