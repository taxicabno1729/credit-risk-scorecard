"""Binning, WoE and IV: exact values on a synthetic bin, non-negativity, train-only edges."""
import numpy as np
import pandas as pd

from src.binning import (
    MIN_CATEGORY_COUNT,
    build_specs,
    make_spec,
    fit_woe,
    bin_values,
    transform_woe,
)


def _two_bin() -> pd.DataFrame:
    # bin a: 30 bad / 20 good; bin b: 10 bad / 40 good  -> 40 bad, 60 good
    return pd.DataFrame(
        {"f": ["a"] * 50 + ["b"] * 50,
         "default": [1] * 30 + [0] * 20 + [1] * 10 + [0] * 40}
    )


def test_woe_and_iv_on_known_two_bin():
    df = _two_bin()
    spec = make_spec(df, "f")
    spec = fit_woe(df, "f", spec)
    eps = 0.5
    pb_a = (30 + eps) / (40 + eps * 2)
    pg_a = (20 + eps) / (60 + eps * 2)
    pb_b = (10 + eps) / (40 + eps * 2)
    pg_b = (40 + eps) / (60 + eps * 2)
    assert spec["woe"]["a"] == round(float(np.log(pb_a / pg_a)), 4)
    assert spec["woe"]["b"] == round(float(np.log(pb_b / pg_b)), 4)
    expected_iv = (pb_a - pg_a) * np.log(pb_a / pg_a) + (pb_b - pg_b) * np.log(pb_b / pg_b)
    assert abs(spec["iv"] - expected_iv) < 1e-3
    assert spec["iv"] > 0
    # higher-risk bin (a) must carry the higher WoE
    assert spec["woe"]["a"] > spec["woe"]["b"]


def test_iv_is_non_negative_for_arbitrary_tables():
    rng = np.random.default_rng(7)
    for _ in range(20):
        n = 80
        df = pd.DataFrame(
            {
                "f": rng.choice(["x", "y", "z"], size=n),
                "default": rng.integers(0, 2, size=n),
            }
        )
        specs = build_specs(df, ["f"])
        assert specs["f"]["iv"] >= 0.0


def test_rare_categories_merge_into_other():
    df = pd.DataFrame(
        {"f": ["common"] * 60 + ["rare"] * (MIN_CATEGORY_COUNT - 1),
         "default": [1, 0] * 29 + [1, 0] + [0] * (MIN_CATEGORY_COUNT - 1)}
    )
    spec = make_spec(df, "f")
    assert "rare" not in spec["bins"]
    assert "OTHER" in spec["bins"]
    assert spec["rare_merged"] == ["rare"]


def test_continuous_edges_are_train_quantiles_only():
    train = pd.DataFrame({"credit_amount": np.arange(100, 600, 10.0), "default": 0})
    spec = make_spec(train, "credit_amount")
    assert spec["kind"] == "continuous"
    expected = sorted(set(np.quantile(train["credit_amount"], [0.2, 0.4, 0.6, 0.8]).tolist()))
    assert np.allclose(spec["edges"], expected)
    # extreme test values still fall into the defined bins
    labels = bin_values(pd.Series([-1e9, 1e9, np.nan]), spec)
    assert labels.iloc[0] == spec["bins"][0]
    assert labels.iloc[1] == spec["bins"][-1]
    assert labels.iloc[2] == "MISSING"


def test_unseen_category_maps_to_zero_woe_in_transform():
    train = pd.DataFrame(
        {"f": ["c1"] * 30 + ["c2"] * 30,
         "default": [1, 0] * 15 + [1, 0] * 15}
    )
    specs = build_specs(train, ["f"])
    test = pd.DataFrame({"f": ["never-seen"], "default": [0]})
    out = transform_woe(test, specs, ["f"])
    assert out.iloc[0, 0] == 0.0


def test_woe_orientation_riskier_bin_is_positive_relative():
    df = _two_bin()
    spec = fit_woe(df, "f", make_spec(df, "f"))
    rows = {r["bin"]: r for r in spec["table"]}
    assert rows["a"]["bad_rate"] > rows["b"]["bad_rate"]
    assert rows["a"]["woe"] > 0  # bad-rate above the overall 40% base
    assert sum(r["n"] for r in spec["table"]) == len(df)
