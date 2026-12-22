"""Scorecard scaling: factor/offset, points formula, score <-> PD identity, direction."""
import numpy as np
import pandas as pd

from src.binning import build_specs, transform_woe
from src.run_analysis import FEATURES, IV_MIN, split_train_test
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


def test_scale_params_match_definition():
    sp = scale_params()
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS_GOOD)
    assert abs(sp["factor"] - factor) < 1e-4
    assert abs(sp["offset"] - offset) < 1e-4
    # +50 points doubles the good:bad odds -> factor ln(2) = 50
    assert abs(sp["factor"] * np.log(2) - PDO) < 1e-3


def test_pd_from_score_inverts_score_scaling():
    sp = scale_params()
    score = np.array([300.0, 420.0, 600.0, 700.0])
    pd_ = pd_from_score(score, sp)
    good_bad_odds = (1 - pd_) / pd_
    assert np.allclose(score, sp["offset"] + sp["factor"] * np.log(good_bad_odds), atol=1e-6)
    assert np.all(np.diff(pd_) < 0)  # score up -> PD down


def test_points_formula_and_risk_direction():
    specs = {"f": {"woe": {"lo": -0.5, "hi": 0.5}}}
    card = {"intercept": 0.0, "coefficients": {"f": 1.0}}
    pts = build_points(specs, card, ["f"])
    hi = pts["parameter_points"]["f"]["hi"]
    lo = pts["parameter_points"]["f"]["lo"]
    assert abs(hi - (-pts["factor"] * 1.0 * 0.5)) < 1e-3
    assert hi < lo  # riskier bin (higher WoE) earns fewer points


def test_scorecard_scores_equal_scaled_logit_on_real_split():
    df = pd.read_csv("data/german_credit.csv")
    train, test = split_train_test(df)
    specs = build_specs(train, FEATURES)
    feats = [f for f in FEATURES if specs[f]["iv"] >= IV_MIN]
    x_train = transform_woe(train, specs, feats)
    x_test = transform_woe(test, specs, feats)
    card = fit_scorecard(x_train, train["default"].to_numpy(), feats)
    pts = build_points(specs, card, feats)

    score = score_frame(test, specs, pts, feats)
    logit = card["intercept"] + x_test[feats].to_numpy() @ np.array(
        [card["coefficients"][f] for f in feats]
    )
    assert np.allclose(score, pts["offset"] - pts["factor"] * logit, atol=5e-3)

    # probabilities from the score equal the model's own predict_proba
    p_score = pd_from_score(score, pts)
    p_model = card["model"].predict_proba(x_test[feats].to_numpy())[:, 1]
    assert np.allclose(p_score, p_model, atol=1e-3)

    # good borrowers score higher than bad borrowers
    y = test["default"].to_numpy()
    assert score[y == 0].mean() > score[y == 1].mean()

    # base points are the intercept-mapped part of the scale
    assert abs(pts["base_points"] - (pts["offset"] - pts["factor"] * card["intercept"])) < 1e-3
