#!/usr/bin/env python3
"""Credit-risk scorecard analysis -> results.json + CSVs + score chart.

Split: stratified 70/30 by default, seed 42. Binning, WoE, IV, coefficients,
score scaling, the GBM baseline and the approval cut-off are all fitted on the
training split only; every reported number is out-of-sample (test) unless it is
explicitly labelled train.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.binning import (
    CATEGORICAL,
    CONTINUOUS,
    DISCRETE_NUMERIC,
    SMOOTHING,
    MIN_CATEGORY_COUNT,
    build_specs,
    transform_woe,
)
from src.codebook import CODEBOOK, FIELD_NOTES, label
from src.economics import (
    LGD,
    SPREAD_OVER_FUNDING,
    TARGET_APPROVAL_RATES,
    band_table,
    choose_cutoff,
    cutoff_table,
    loan_economics,
    summarize_cohort,
)
from src.metrics import (
    auc_score,
    brier_score,
    expected_calibration_error,
    gini,
    ks_stat,
    log_loss_score,
    reliability_curve,
)
from src.scorecard import (
    BASE_ODDS_GOOD,
    BASE_SCORE,
    PDO,
    build_points,
    fit_scorecard,
    pd_from_score,
    scale_params,
    score_frame,
)

DATA = Path("data/german_credit.csv")
OUT = Path("results.json")
BANDS = Path("score_bands.csv")
CUTOFFS = Path("cutoff_table.csv")
SVG = Path("score_distribution.svg")

SEED = 42
TEST_FRACTION = 0.30
IV_MIN = 0.02  # fixed scorecard rule: features below this train IV are dropped

FEATURES = CONTINUOUS + DISCRETE_NUMERIC + CATEGORICAL
EXCLUDED = {
    "age_years": "protected attribute (age) — fair-lending exclusion",
    "personal_status": "encodes sex and marital status — protected attribute",
    "foreign_worker": "nationality/origin — protected attribute",
}


def split_train_test(df: pd.DataFrame):
    """Stratified by default, deterministic."""
    rng = np.random.default_rng(SEED)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for _, grp in df.groupby("default", sort=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = int(round(len(idx) * TEST_FRACTION))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return (
        df.loc[sorted(train_idx)].reset_index(drop=True),
        df.loc[sorted(test_idx)].reset_index(drop=True),
    )


def model_metrics(y: np.ndarray, pd_: np.ndarray) -> dict:
    auc = auc_score(y, pd_)
    return {
        "auc": round(auc, 4),
        "gini": round(gini(auc), 4),
        "ks": round(ks_stat(y, pd_), 4),
        "brier": round(brier_score(y, pd_), 4),
        "ece": round(expected_calibration_error(y, pd_), 4),
        "log_loss": round(log_loss_score(y, pd_), 4),
    }


def fit_from_specs(train: pd.DataFrame, test: pd.DataFrame, specs: dict, features: list[str]) -> dict:
    """Fit logistic on WoE columns, translate to points, and score both splits."""
    x_train = transform_woe(train, specs, features)
    x_test = transform_woe(test, specs, features)
    card = fit_scorecard(x_train, train["default"].to_numpy(), features)
    points = build_points(specs, card, features)
    return {
        "card": card,
        "points": points,
        "score_train": score_frame(train, specs, points, features),
        "score_test": score_frame(test, specs, points, features),
    }


def gbm_baseline(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> dict:
    """Gradient boosting on the raw features (no WoE), for discrimination comparison."""
    cat_cols = [f for f in features if f not in CONTINUOUS]
    num_cols = [f for f in features if f in CONTINUOUS]
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    gbm = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=3, random_state=SEED
    )
    pipe = Pipeline([("prep", prep), ("gbm", gbm)])
    pipe.fit(train[features], train["default"].to_numpy())
    p = pipe.predict_proba(test[features])[:, 1]
    return {"metrics": model_metrics(test["default"].to_numpy(), p), "model": "HistGradientBoosting, raw features"}


def score_summary(score: np.ndarray, y: np.ndarray) -> dict:
    s = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    return {
        "min": round(float(s.min()), 2),
        "mean": round(float(s.mean()), 2),
        "max": round(float(s.max()), 2),
        "mean_good": round(float(s[y == 0].mean()), 2),
        "mean_bad": round(float(s[y == 1].mean()), 2),
    }


def write_svg(path: Path, score_good: np.ndarray, score_bad: np.ndarray) -> None:
    """Simple grouped histogram of score by outcome (stdlib SVG)."""
    lo = float(min(score_good.min(), score_bad.min()))
    hi = float(max(score_good.max(), score_bad.max()))
    bins = np.linspace(lo, hi, 21)
    hg, _ = np.histogram(score_good, bins=bins)
    hb, _ = np.histogram(score_bad, bins=bins)
    peak = max(int(hg.max()), int(hb.max()), 1)
    W, H, left, top, bottom = 760, 360, 56, 28, 48
    plot_w, plot_h = W - left - 20, H - top - bottom
    bw = plot_w / 20
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="56" y="18" font-family="Helvetica,Arial" font-size="14" font-weight="bold">Score distribution by outcome (test split)</text>',
    ]
    for i in range(20):
        x = left + i * bw
        h1 = hg[i] / peak * plot_h
        h2 = hb[i] / peak * plot_h
        parts.append(f'<rect x="{x + 1:.1f}" y="{top + plot_h - h1:.1f}" width="{bw / 2 - 1:.1f}" height="{h1:.1f}" fill="#2563eb"/>')
        parts.append(f'<rect x="{x + bw / 2:.1f}" y="{top + plot_h - h2:.1f}" width="{bw / 2 - 1:.1f}" height="{h2:.1f}" fill="#dc2626"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>')
    for i in range(0, 21, 5):
        x = left + i * bw
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 16}" font-family="Helvetica,Arial" font-size="10" text-anchor="middle">{bins[i]:.0f}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.0f}" y="{H - 10}" font-family="Helvetica,Arial" font-size="11" text-anchor="middle">score</text>')
    parts.append(f'<text x="14" y="{top + plot_h / 2:.0f}" font-family="Helvetica,Arial" font-size="11" text-anchor="middle" transform="rotate(-90 14 {top + plot_h / 2:.0f})">loans</text>')
    parts.append('<rect x="560" y="14" width="10" height="10" fill="#2563eb"/><text x="574" y="23" font-family="Helvetica,Arial" font-size="11">good (repaid)</text>')
    parts.append('<rect x="660" y="14" width="10" height="10" fill="#dc2626"/><text x="674" y="23" font-family="Helvetica,Arial" font-size="11">bad (default)</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> int:
    df = pd.read_csv(DATA)
    train, test = split_train_test(df)
    y_train = train["default"].to_numpy()
    y_test = test["default"].to_numpy()

    # ---- binning/WoE on train only; fixed IV floor drops weak features ----
    specs = build_specs(train, FEATURES, "default")
    model_features = [f for f in FEATURES if specs[f]["iv"] >= IV_MIN]
    dropped_low_iv = [f for f in FEATURES if f not in model_features]

    fit = fit_from_specs(train, test, specs, model_features)
    card, points = fit["card"], fit["points"]
    score_train, score_test = fit["score_train"], fit["score_test"]
    pd_train = pd_from_score(score_train, points)
    pd_test = pd_from_score(score_test, points)

    metrics = {
        "train": model_metrics(y_train, pd_train),
        "test": model_metrics(y_test, pd_test),
        "gbm_baseline_test": gbm_baseline(train, test, model_features)["metrics"],
    }

    # sensitivity 1: keep all 17 allowed features (incl. low-IV / counter-signed ones)
    fit_full = fit_from_specs(train, test, specs, FEATURES)
    metrics["sensitivity_all_17_features_test"] = model_metrics(
        y_test, pd_from_score(fit_full["score_test"], fit_full["points"])
    )
    # sensitivity 2: include the three protected attributes
    all_features = FEATURES + list(EXCLUDED)
    specs_all20 = build_specs(train, all_features, "default")
    fit_all = fit_from_specs(train, test, specs_all20, all_features)
    pd_all_test = pd_from_score(fit_all["score_test"], fit_all["points"])
    metrics["sensitivity_with_protected_features_test"] = model_metrics(y_test, pd_all_test)

    # ---- IV table ----
    iv_rows = []
    for f in FEATURES:
        spec = specs[f]
        rows = []
        for r in spec["table"]:
            b = r["bin"]
            rows.append(
                {
                    **r,
                    "label": label(f, b),
                    "points": round(
                        float(points["parameter_points"].get(f, {}).get(b, 0.0)), 2
                    ),
                }
            )
        iv_rows.append(
            {
                "feature": f,
                "kind": spec["kind"],
                "iv": spec["iv"],
                "n_bins": len(spec["bins"]),
                "kept": f in model_features,
                "bins": rows,
            }
        )
    iv_rows.sort(key=lambda r: r["iv"], reverse=True)

    # ---- calibration ----
    calibration = {
        "brier": round(brier_score(y_test, pd_test), 4),
        "ece": round(expected_calibration_error(y_test, pd_test), 4),
        "reliability": reliability_curve(y_test, pd_test),
    }

    # ---- economics ----
    econ_train = loan_economics(train, pd_train)
    econ_test = loan_economics(test, pd_test)
    cut = choose_cutoff(score_train, econ_train)
    approve_all_test = summarize_cohort(econ_test, np.ones(len(test), dtype=bool))
    if cut["threshold"] is None:
        train_mask = np.zeros(len(train), dtype=bool)
        test_mask = np.zeros(len(test), dtype=bool)
    else:
        train_mask = score_train >= cut["threshold"]
        test_mask = score_test >= cut["threshold"]
    chosen = {
        "threshold": round(cut["threshold"], 2) if cut["threshold"] is not None else None,
        "selected_on": "max total expected profit on train",
        "train": summarize_cohort(econ_train, train_mask),
        "test": summarize_cohort(econ_test, test_mask),
    }
    cutoffs = cutoff_table(score_train, test, score_test, pd_test, TARGET_APPROVAL_RATES)
    bands = band_table(test, score_test, pd_test, n_bands=10)

    with BANDS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bands[0].keys()))
        w.writeheader()
        w.writerows(bands)
    with CUTOFFS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cutoffs[0].keys()))
        w.writeheader()
        w.writerows(cutoffs)
    write_svg(SVG, score_test[y_test == 0], score_test[y_test == 1])

    results = {
        "config": {
            "seed": SEED,
            "test_fraction": TEST_FRACTION,
            "split_strategy": "stratified by default, 70/30",
            "woe_smoothing": SMOOTHING,
            "min_category_count": MIN_CATEGORY_COUNT,
            "iv_min": IV_MIN,
            "score_scale": {
                **scale_params(),
                "base_score": BASE_SCORE,
                "base_odds_good": BASE_ODDS_GOOD,
                "pdo": PDO,
                "meaning": "600 points at 50:1 good:bad odds; +50 points doubles good:bad odds",
            },
            "economics": {
                "lgd": LGD,
                "spread_over_funding": SPREAD_OVER_FUNDING,
                "ead": "credit_amount",
                "price": "flat spread over funding for all approved loans; no risk-based pricing",
            },
        },
        "dataset": {
            "n": int(len(df)),
            "defaults": int(df["default"].sum()),
            "default_rate": round(float(df["default"].mean()), 4),
            "model_features": model_features,
            "dropped_low_iv": dropped_low_iv,
            "excluded_features": EXCLUDED,
            "field_notes": FIELD_NOTES,
            "source": "UCI Statlog German Credit, 1000 rows, 20 application features",
        },
        "split": {
            "train": int(len(train)), "test": int(len(test)),
            "train_defaults": int(y_train.sum()), "test_defaults": int(y_test.sum()),
            "train_default_rate": round(float(y_train.mean()), 4),
            "test_default_rate": round(float(y_test.mean()), 4),
        },
        "scorecard": {
            "converged": card["converged"],
            "intercept": round(card["intercept"], 4),
            "base_points": points["base_points"],
            "coefficients": card["coefficients"],
            "points": points["parameter_points"],
            "factor": points["factor"],
            "offset": points["offset"],
            "sign_check": {
                "negative_coefficients": [
                    f for f, c in card["coefficients"].items() if c < 0
                ],
                "note": "WoE is oriented higher = riskier, so a negative coefficient flags "
                        "collinearity or a weak feature for scorecard review; kept in the "
                        "sensitivity run as an explicit check.",
            },
        },
        "metrics": metrics,
        "iv_ranking": iv_rows,
        "score_stats": {
            "train": score_summary(score_train, y_train),
            "test": score_summary(score_test, y_test),
        },
        "calibration": calibration,
        "economics": {
            "approve_all_test": approve_all_test,
            "optimal_cutoff": chosen,
            "cutoff_table": cutoffs,
            "score_bands_test": bands,
        },
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    print(f"wrote {OUT}, {BANDS}, {CUTOFFS}, {SVG}")
    print(f"  split train {len(train)} ({y_train.sum()} bad) / test {len(test)} ({y_test.sum()} bad)")
    print(f"  test: AUC {metrics['test']['auc']} Gini {metrics['test']['gini']} KS {metrics['test']['ks']} "
          f"Brier {metrics['test']['brier']} ECE {metrics['test']['ece']}")
    print(f"  GBM test: AUC {metrics['gbm_baseline_test']['auc']} Gini {metrics['gbm_baseline_test']['gini']} KS {metrics['gbm_baseline_test']['ks']}")
    print(f"  score: base {points['base_points']} points | good mean {results['score_stats']['test']['mean_good']} "
          f"bad mean {results['score_stats']['test']['mean_bad']}")
    print(f"  cutoff {chosen['threshold']} -> test approval {chosen['test']['approval_rate']} "
          f"bad rate {chosen['test']['bad_rate']} expected profit {chosen['test']['expected_profit']:,.0f} "
          f"realized {chosen['test']['realized_profit']:,.0f}")
    print(f"  approve-all test: bad rate {approve_all_test['bad_rate']} expected profit {approve_all_test['expected_profit']:,.0f} "
          f"realized {approve_all_test['realized_profit']:,.0f}")
    print(f"  top IV: " + ", ".join(f"{r['feature']} {r['iv']}" for r in iv_rows[:5]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
