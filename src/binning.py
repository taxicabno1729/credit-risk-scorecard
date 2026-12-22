"""Train-only binning, Weight of Evidence and Information Value.

Conventions
-----------
- WoE(bin) = ln( P(bin | bad) / P(bin | good) ), so a higher WoE means higher risk.
- IV = sum_b (P(b | bad) - P(b | good)) * WoE(b) >= 0.
- A half-count smoothing (`SMOOTHING`) is applied per bin so a bin with zero bads
  or zeros goods gets a finite WoE instead of +/- infinity.
- Bins (quantile edges / rare-level merge) are derived from the training frame
  only and merely applied to any other frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMOOTHING = 0.5
MIN_CATEGORY_COUNT = 25
CONTINUOUS = ["duration_months", "credit_amount"]
DISCRETE_NUMERIC = ["installment_rate", "residence_since", "existing_credits", "num_dependents"]
CATEGORICAL = [
    "checking_status", "credit_history", "purpose", "savings_status",
    "employment_since", "other_parties", "property", "other_payment_plans",
    "housing", "job", "telephone",
]
NUMERIC = CONTINUOUS + DISCRETE_NUMERIC


def _continuous_bins(edges: list[float]) -> list[str]:
    if not edges:
        return ["all"]
    bins = [f"<= {edges[0]:g}"]
    for lo, hi in zip(edges, edges[1:]):
        bins.append(f"({lo:g}, {hi:g}]")
    bins.append(f"> {edges[-1]:g}")
    return bins


def make_spec(train: pd.DataFrame, feature: str) -> dict:
    """Derive a binning spec from the training frame only."""
    if feature in CONTINUOUS:
        x = pd.to_numeric(train[feature], errors="coerce")
        qs = x.quantile([0.2, 0.4, 0.6, 0.8]).dropna().unique()
        edges = sorted({float(v) for v in qs})
        return {"kind": "continuous", "edges": edges, "bins": _continuous_bins(edges)}

    s = train[feature].astype(str)
    counts = s.value_counts()
    keep = sorted(counts[counts >= MIN_CATEGORY_COUNT].index.tolist())
    rare = sorted(counts[counts < MIN_CATEGORY_COUNT].index.tolist())
    bins = list(keep)
    if rare:
        bins.append("OTHER")
    return {"kind": "categorical", "bins": bins, "rare_merged": rare}


def bin_values(series: pd.Series, spec: dict) -> pd.Series:
    """Map raw values to bin labels according to a fitted spec."""
    if spec["kind"] == "continuous":
        x = pd.to_numeric(series, errors="coerce")
        out = pd.cut(
            x,
            bins=[-np.inf, *spec["edges"], np.inf],
            labels=spec["bins"],
            right=True,
        ).astype(object)
        out = out.where(out.notna(), "MISSING")
        return out.astype(str)

    s = series.astype(str)
    out = s.where(s.isin(spec["bins"]), "OTHER")
    return out


def fit_woe(train: pd.DataFrame, feature: str, spec: dict, target: str = "default") -> dict:
    """Attach per-bin WoE, IV and the bin table to `spec` using training rows."""
    y = train[target].to_numpy(dtype=int)
    labels = bin_values(train[feature], spec).to_numpy()
    n_bad = int(y.sum())
    n_good = int(len(y) - n_bad)
    k = len(spec["bins"])
    rows = []
    total_iv = 0.0
    for b in spec["bins"]:
        mask = labels == b
        n = int(mask.sum())
        bad = int(y[mask].sum())
        good = n - bad
        p_bad = (bad + SMOOTHING) / (n_bad + SMOOTHING * k)
        p_good = (good + SMOOTHING) / (n_good + SMOOTHING * k)
        woe = float(np.log(p_bad / p_good))
        iv = float((p_bad - p_good) * woe)
        total_iv += iv
        rows.append(
            {
                "bin": b, "n": n, "bad": bad, "good": good,
                "bad_rate": round(bad / n, 4) if n else None,
                "woe": round(woe, 4),
                "iv": round(iv, 4),
            }
        )
    return {
        **spec,
        "woe": {r["bin"]: r["woe"] for r in rows},
        "iv": round(total_iv, 4),
        "table": rows,
    }


def build_specs(train: pd.DataFrame, features: list[str], target: str = "default") -> dict[str, dict]:
    """Fit binning + WoE + IV for every feature on the training frame only."""
    specs = {}
    for f in features:
        spec = make_spec(train, f)
        specs[f] = fit_woe(train, f, spec, target)
    return specs


def transform_woe(df: pd.DataFrame, specs: dict[str, dict], features: list[str]) -> pd.DataFrame:
    """Replace each feature with its WoE. Unseen/missing bins map to WoE 0.0."""
    out = {}
    for f in features:
        labels = bin_values(df[f], specs[f])
        woe = specs[f]["woe"]
        out[f] = labels.map(lambda b: float(woe.get(b, 0.0))).to_numpy(dtype=float)
    return pd.DataFrame(out, index=df.index)
