"""results.json schema, internal identities, and train-only verification."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.binning import build_specs, transform_woe  # noqa: E402
from src.economics import choose_cutoff, loan_economics  # noqa: E402
from src.metrics import auc_score  # noqa: E402
from src.run_analysis import EXCLUDED, FEATURES, IV_MIN, split_train_test  # noqa: E402
from src.scorecard import (  # noqa: E402
    build_points,
    fit_scorecard,
    pd_from_score,
    score_frame,
)


def _res() -> dict:
    return json.loads((ROOT / "results.json").read_text())


def _df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "german_credit.csv")


def _refit(train: pd.DataFrame, features: list[str]):
    specs = build_specs(train, features)
    x = transform_woe(train, specs, features)
    card = fit_scorecard(x, train["default"].to_numpy(), features)
    pts = build_points(specs, card, features)
    return specs, card, pts


def test_schema_keys_present():
    r = _res()
    for k in ("config", "dataset", "split", "scorecard", "metrics", "iv_ranking",
              "score_stats", "calibration", "economics"):
        assert k in r
    assert set(r["metrics"]) >= {
        "train", "test", "gbm_baseline_test",
        "sensitivity_all_17_features_test", "sensitivity_with_protected_features_test",
    }


def test_split_sizes_and_stratification():
    r = _res()
    assert r["split"]["train"] == 700 and r["split"]["test"] == 300
    assert r["split"]["train_defaults"] == 210 and r["split"]["test_defaults"] == 90
    assert r["dataset"]["n"] == 1000
    assert r["dataset"]["defaults"] == 300


def test_metric_identities():
    r = _res()
    for split in ("train", "test"):
        m = r["metrics"][split]
        assert abs(m["gini"] - round(2 * m["auc"] - 1, 4)) <= 2e-4
        assert 0.5 < m["auc"] <= 1.0 and 0.0 <= m["ks"] <= 1.0
    for extra in ("gbm_baseline_test", "sensitivity_all_17_features_test",
                  "sensitivity_with_protected_features_test"):
        m = r["metrics"][extra]
        assert 0.5 < m["auc"] <= 1.0
        assert abs(m["gini"] - round(2 * m["auc"] - 1, 4)) <= 2e-4


def test_feature_policy():
    r = _res()
    feats = r["dataset"]["model_features"]
    dropped = r["dataset"]["dropped_low_iv"]
    excluded = set(r["dataset"]["excluded_features"])
    assert len(feats) == 12 and len(dropped) == 5 and len(excluded) == 3
    assert set(feats).isdisjoint(dropped) and set(feats).isdisjoint(excluded)
    assert set(feats) | set(dropped) | excluded == set(FEATURES) | set(EXCLUDED)
    assert excluded == set(EXCLUDED)
    assert r["scorecard"]["sign_check"]["negative_coefficients"] == []
    assert r["scorecard"]["converged"] is True


def test_iv_table_sorted_nonnegative_and_consistent():
    r = _res()
    rows = r["iv_ranking"]
    assert len(rows) == 17
    ivs = [row["iv"] for row in rows]
    assert all(v >= 0 for v in ivs)
    assert ivs == sorted(ivs, reverse=True)
    for row in rows:
        assert row["kept"] == (row["iv"] >= r["config"]["iv_min"])
        assert len(row["bins"]) == row["n_bins"]
        assert sum(b["n"] for b in row["bins"]) == 700
        if not row["kept"]:
            assert all(b["points"] == 0.0 for b in row["bins"])


def test_scorecard_points_cover_every_kept_bin():
    r = _res()
    kept = {row["feature"]: row for row in r["iv_ranking"] if row["kept"]}
    for f, row in kept.items():
        assert set(r["scorecard"]["points"][f]) == {b["bin"] for b in row["bins"]}


def test_score_stats_and_base_points():
    r = _res()
    for split in ("train", "test"):
        ss = r["score_stats"][split]
        assert ss["mean_good"] > ss["mean_bad"]
    sc = r["scorecard"]
    scale = r["config"]["score_scale"]
    assert abs(sc["base_points"] - (scale["offset"] - scale["factor"] * sc["intercept"])) < 0.01
    assert abs(scale["factor"] * np.log(2) - scale["pdo"]) < 1e-2


def test_calibration_artifact():
    r = _res()
    c = r["calibration"]
    assert sum(row["n"] for row in c["reliability"]) == 300
    assert c["brier"] == r["metrics"]["test"]["brier"]
    assert 0.0 <= c["ece"] <= 1.0


def test_band_table_is_ten_equal_bands_with_falling_pd():
    r = _res()
    bands = r["economics"]["score_bands_test"]
    assert len(bands) == 10
    assert sum(b["n"] for b in bands) == 300
    assert all(b["n"] == 30 for b in bands)
    avg_pd = [b["avg_pd"] for b in bands]
    assert all(avg_pd[i] > avg_pd[i + 1] for i in range(len(avg_pd) - 1))
    assert all(b["score_min"] <= b["score_max"] for b in bands)


def test_economics_identities_and_cutoff_monotonicity():
    r = _res()
    e = r["economics"]
    aa = e["approve_all_test"]
    assert aa["approval_rate"] == 1.0
    assert abs(aa["income"] - aa["expected_loss"] - aa["expected_profit"]) < 0.02
    assert abs(aa["income"] - 0.06 * aa["ead_total"]) < 0.02

    opt = e["optimal_cutoff"]
    assert opt["threshold"] is not None
    assert opt["test"]["approval_rate"] < 1.0
    assert opt["test"]["bad_rate"] < aa["bad_rate"]
    assert opt["test"]["expected_profit"] > aa["expected_profit"]
    assert abs(opt["test"]["realized_profit"] - opt["test"]["expected_profit"]) < 2500  # small sample

    rows = e["cutoff_table"]
    assert len(rows) == 6
    approvals = [row["approval_rate"] for row in rows]
    assert approvals[0] == 1.0
    assert all(approvals[i] >= approvals[i + 1] for i in range(len(approvals) - 1))
    thresholds = [row["threshold"] for row in rows[1:]]
    assert all(thresholds[i] <= thresholds[i + 1] for i in range(len(thresholds) - 1))


def test_results_reproducible_from_committed_data():
    """Re-fit from the raw CSV on train only and match the committed numbers."""
    r = _res()
    df = _df()
    train, test = split_train_test(df)
    specs = build_specs(train, FEATURES)
    feats = [f for f in FEATURES if specs[f]["iv"] >= IV_MIN]
    assert feats == r["dataset"]["model_features"]
    x_train = transform_woe(train, specs, feats)
    card = fit_scorecard(x_train, train["default"].to_numpy(), feats)
    pts = build_points(specs, card, feats)
    score_train = score_frame(train, specs, pts, feats)
    score_test = score_frame(test, specs, pts, feats)
    pd_test = pd_from_score(score_test, pts)

    assert round(auc_score(test["default"].to_numpy(), pd_test), 4) == r["metrics"]["test"]["auc"]
    cut = choose_cutoff(
        score_train, loan_economics(train, pd_from_score(score_train, pts))
    )
    assert round(cut["threshold"], 2) == r["economics"]["optimal_cutoff"]["threshold"]
    assert abs(cut["train_expected_profit"] - r["economics"]["optimal_cutoff"]["train"]["expected_profit"]) < 1.0


def test_test_features_do_not_influence_bins_woe_or_coefficients():
    """Train-only rule: corrupting every test feature leaves bins/WoE/IV/fit unchanged."""
    df = _df()
    df["row_id"] = np.arange(len(df))
    train, test = split_train_test(df)
    specs = build_specs(train, FEATURES)
    feats = [f for f in FEATURES if specs[f]["iv"] >= IV_MIN]
    _, card, _ = _refit(train, feats)

    corrupted = df.copy()
    is_test = corrupted["row_id"].isin(test["row_id"])
    corrupted.loc[is_test, "credit_amount"] = 9_999_999
    corrupted.loc[is_test, "duration_months"] = 120
    corrupted.loc[is_test, "checking_status"] = "A99"

    train2, test2 = split_train_test(corrupted)
    assert train2["row_id"].tolist() == train["row_id"].tolist()
    assert test2["row_id"].tolist() == test["row_id"].tolist()

    specs2 = build_specs(train2, FEATURES)
    for f in FEATURES:
        assert specs2[f].get("edges") == specs[f].get("edges")
        assert specs2[f]["bins"] == specs[f]["bins"]
        assert specs2[f]["woe"] == specs[f]["woe"]
        assert specs2[f]["iv"] == specs[f]["iv"]
    _, card2, _ = _refit(train2, feats)
    assert card2["coefficients"] == card["coefficients"]
    assert round(card2["intercept"], 6) == round(card["intercept"], 6)
