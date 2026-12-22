"""Economics: EL formula, cutoff selection, monotonic approval table."""
import numpy as np
import pandas as pd

from src.economics import (
    LGD,
    SPREAD_OVER_FUNDING,
    band_table,
    choose_cutoff,
    cutoff_table,
    loan_economics,
    summarize_cohort,
)


def test_loan_economics_formula():
    df = pd.DataFrame({"credit_amount": [100.0, 200.0], "default": [1, 0]})
    econ = loan_economics(df, np.array([0.8, 0.1]))
    assert np.allclose(econ["expected_loss"], [0.8 * LGD * 100, 0.1 * LGD * 200])
    assert np.allclose(econ["income"], [SPREAD_OVER_FUNDING * 100, SPREAD_OVER_FUNDING * 200])
    assert np.allclose(econ["expected_profit"], econ["income"] - econ["expected_loss"])
    assert np.allclose(econ["realized_profit"], [6 - 45, 12 - 0])
    # explicit numbers: EL 36 / 9, income 6 / 12, expected profit -30 / 3
    assert np.allclose(econ["expected_loss"], [36.0, 9.0])
    assert np.allclose(econ["expected_profit"], [-30.0, 3.0])


def test_summarize_cohort_rates():
    df = pd.DataFrame({"credit_amount": [100.0, 100.0, 100.0], "default": [1, 0, 0]})
    econ = loan_economics(df, np.array([0.5, 0.5, 0.1]))
    s = summarize_cohort(econ, np.array([True, False, True]))
    assert s["approved"] == 2
    assert s["approval_rate"] == round(2 / 3, 4)
    assert s["bad_rate"] == 0.5
    assert abs(s["avg_pd"] - 0.3) < 1e-9
    assert abs(s["expected_loss"] - (0.5 * LGD * 100 + 0.1 * LGD * 100)) < 1e-9
    assert s["realized_profit"] == round(2 * 6 - 45, 2)
    empty = summarize_cohort(econ, np.array([False, False, False]))
    assert empty["approved"] == 0 and empty["approval_rate"] == 0.0


def test_choose_cutoff_maximises_train_expected_profit():
    # expected profit per 100 EAD at 6% spread: -30, -21, +1.5, +5.1
    econ = pd.DataFrame(
        {
            "ead": [100.0] * 4,
            "pd": [0.8, 0.6, 0.1, 0.02],
            "default": [1, 1, 0, 0],
            "expected_loss": [0.45 * 100 * x for x in (0.8, 0.6, 0.1, 0.02)],
            "income": [6.0] * 4,
            "expected_profit": [-30.0, -21.0, 1.5, 5.1],
            "realized_profit": [0.0] * 4,
        }
    )
    cut = choose_cutoff(np.array([1.0, 2.0, 3.0, 4.0]), econ)
    # approve score>=3 -> 1.5 + 5.1 = 6.6 vs >=4 -> 5.1, >=2 -> -14.4, >=1 -> -44.4
    assert cut["threshold"] == 3.0
    assert cut["train_expected_profit"] == 6.6


def test_choose_cutoff_groups_tied_scores():
    econ = pd.DataFrame({"expected_profit": [-5.0, 4.0, 4.0, 0.0]})
    cut = choose_cutoff(np.array([1.0, 2.0, 2.0, 3.0]), econ)
    # ties at score 2 must be approved together -> 8.0, not one of them -> 4.0
    assert cut["threshold"] == 2.0
    assert cut["train_expected_profit"] == 8.0


def test_choose_cutoff_approves_nobody_when_profits_negative():
    econ = pd.DataFrame({"expected_profit": [-5.0, -2.0, -1.0]})
    cut = choose_cutoff(np.array([1.0, 2.0, 3.0]), econ)
    assert cut["threshold"] is None


def test_cutoff_table_approval_rates_are_monotone():
    df = pd.DataFrame(
        {"credit_amount": np.full(200, 100.0), "default": (np.arange(200) % 10 == 0).astype(int)}
    )
    test_pd = np.linspace(0.01, 0.9, 200)
    test_scores = -test_pd * 100
    train_scores = np.linspace(-90, -1, 200)
    rows = cutoff_table(train_scores, df, test_scores, test_pd, [1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    approvals = [r["approval_rate"] for r in rows]
    assert approvals[0] == 1.0
    assert all(approvals[i] >= approvals[i + 1] for i in range(len(approvals) - 1))
    # as the target rate falls the threshold rises (first row is approve-all, no threshold)
    thresholds = [r["threshold"] for r in rows[1:]]
    assert all(thresholds[i] <= thresholds[i + 1] for i in range(len(thresholds) - 1))


def test_band_table_is_equal_count_and_risk_monotone():
    n = 100
    df = pd.DataFrame({"credit_amount": np.full(n, 100.0), "default": np.zeros(n, dtype=int)})
    pd_ = np.linspace(0.01, 0.99, n)
    scores = -pd_ * 100  # lowest score = highest PD
    bands = band_table(df, scores, pd_, n_bands=10)
    assert len(bands) == 10
    assert sum(b["n"] for b in bands) == n
    assert all(b["n"] == 10 for b in bands)
    avg_pds = [b["avg_pd"] for b in bands]
    assert all(avg_pds[i] > avg_pds[i + 1] for i in range(len(avg_pds) - 1))
    assert bands[0]["score_min"] <= bands[0]["score_max"] < bands[-1]["score_max"]
