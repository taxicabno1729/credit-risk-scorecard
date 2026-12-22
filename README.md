# credit-risk-scorecard

A traditional credit scorecard in Python: train-only binning, Weight of Evidence
(WoE) and Information Value (IV), an unregularised logistic model scaled to
points, held-out discrimination and calibration, and the approval cut-off that
follows when the price is a flat spread over funding.

Built for credit-risk DS roles (Midland Credit, Zable, Airwallex Lending).

## Data

`data/german_credit.csv` — UCI Statlog **German Credit**, 1,000 rows, 20
application-time features, binary target `default` (1 = bad, 0 = good):
**300 defaults (30%)**. `credit_amount` is in DM and is used as EAD. The CSV is
reproducible from UCI with `scripts/download_data.py`; `src/codebook.py` carries
the value-code labels used in reports.

All figures below are in `results.json` (with `score_bands.csv`,
`cutoff_table.csv`, `score_distribution.svg`) and were produced by
`python3 -m src.run_analysis`.

## Protocol

- **Split**: stratified by default, 70/30, seed 42 → **700 train (210 bad) /
  300 test (90 bad)**. Binning, WoE, IV, coefficients, points, the GBM baseline
  and the cut-off are all fitted on train only; every headline metric is test.
- **Fair-lending exclusions** (before any modelling): `age_years`,
  `personal_status` (encodes sex/marital status), `foreign_worker`
  (nationality). A sensitivity row reports the AUC if they are included.
- **IV floor 0.02**: pre-specified scorecard screen. On the 17 allowed features,
  five fell below 0.02 and were dropped. Two of those (`existing_credits`,
  `job`) had also picked up counter-intuitive (negative) coefficients in an
  initial 17-feature fit; the sensitivity row keeps all 17 so that choice is
  visible rather than hidden.
- **Binning**: continuous features → train quantiles (20/40/60/80%); discrete
  and categorical → levels, rare levels (<25 in train) merged into `OTHER`.
  Unseen test categories map to WoE 0.
- **WoE**: ln(P(bin | bad) / P(bin | good)), so higher WoE = riskier, with a
  0.5 half-count smoothing per bin. IV = Σ (P(b|bad) − P(b|good))·WoE(b) ≥ 0.
- **Model**: `LogisticRegression(penalty=None)` on the 12 WoE columns.
- **Scaling**: 600 points at 50:1 good:bad odds, PDO 50 →
  factor = 50/ln 2 = 72.1348, offset = 317.807, base points = 380.81;
  points = −factor × β × WoE.

## Results

| Model (test split) | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|
| **Scorecard, 12 features** | **0.7713** | **0.5425** | **0.4302** | 0.1755 | 0.0619 |
| — same, train | 0.8294 | 0.6587 | 0.5354 | 0.1489 | 0.0256 |
| GBM baseline, same 12 (HistGradientBoosting) | 0.7629 | 0.5258 | 0.4190 | 0.1743 | 0.0591 |
| Sensitivity: all 17 allowed features | 0.7786 | 0.5572 | 0.4206 | 0.1734 | 0.0731 |
| Sensitivity: all 17 + 3 protected attributes | 0.7847 | 0.5693 | 0.4365 | 0.1710 | 0.0685 |

- The scorecard's discrimination matches (slightly exceeds) a GBM on the same
  features out of sample, and that is the point of a scorecard: interpretable
  points at no measured AUC cost on this sample.
- Train→test AUC drops 0.829 → 0.771 on 300 test loans; with n=300 that gap is
  partly overfitting and partly sampling noise — do not read 0.77 as precise.
- Including the three protected attributes adds only 0.6 pp AUC (0.7713 →
  0.7847); they are excluded by policy anyway.
- No negative coefficients remain (`sign_check` empty); coefficients are in
  `results.json`.

### IV ranking (train)

| Feature | IV | Bins |
|---|---|---|
| checking_status | 0.6630 | 4 |
| credit_history | 0.3246 | 5 |
| duration_months | 0.2352 | 5 |
| purpose | 0.1620 | 7 |
| savings_status | 0.1285 | 5 |
| credit_amount | 0.1046 | 5 |
| property | 0.0941 | 4 |
| other_payment_plans | 0.0920 | 3 |
| employment_since | 0.0774 | 5 |
| housing | 0.0449 | 3 |
| installment_rate | 0.0290 | 4 |
| telephone | 0.0221 | 2 |

Dropped (IV < 0.02): residence_since 0.0073, existing_credits 0.0143,
num_dependents 0.0018, other_parties 0.0136, job 0.0037.

**Example scorecard rows — `checking_status`** (full table in `results.json`):

| Bin | n (train) | Bad rate | WoE | Points |
|---|---|---|---|---|
| A11: < 0 DM | 197 | 50.8% | +0.872 | −52.68 |
| A12: 0–200 DM | 171 | 38.0% | +0.356 | −21.49 |
| A13: ≥ 200 DM | 48 | 20.8% | −0.457 | +27.63 |
| A14: no checking account | 284 | 12.3% | −1.108 | +66.92 |

Higher-risk bins earn fewer points; "no checking account" being the safest bin
is this dataset's pattern, not a general rule.

### Calibration (test)

Brier 0.1755 vs 0.1489 train; ECE 0.0619 vs 0.0256. The reliability curve shows
where the drift sits: the 0.20–0.30 PD bin observed 31.7% (mean PD 24.7%) and
the 0.80–0.90 bin observed 56.3% (mean PD 84.9%). Discrimination survives the
split better than calibration does — on 300 loans, a scorecard overconfident at
the top end. Recalibrating on a holdout (Platt/isotonic) before using PDs for
pricing is the next step, not something claimed here.

## Economics

Assumptions (constants, not fitted):

- **LGD 45%** of EAD; **EAD = credit_amount**.
- **Flat price: 6% spread over funding** for every approved loan (no risk-based
  pricing, no term structure, no amortisation).
- Expected loss = PD × LGD × EAD.
- Expected profit = 6%·EAD − PD·LGD·EAD; realized profit uses the actual default.
- Cut-off chosen on **train** to maximise total expected profit; applied to test.

### Cut-off table (thresholds targeted to train approval rates, evaluated on test)

| Train approval target | Score cut | Test approval | Test bad rate | Avg PD | Expected loss | Income | Expected profit | Realized profit |
|---|---|---|---|---|---|---|---|---|
| 100% (approve all) | — | 100.0% | 30.0% | 31.5% | 170,699 | 59,566 | **−111,133** | −96,783 |
| 90% | 262.93 | 89.0% | 25.5% | 25.5% | 107,158 | 49,293 | −57,864 | −61,286 |
| 80% | 302.45 | 79.3% | 23.1% | 21.1% | 70,447 | 41,416 | −29,031 | −40,026 |
| 70% | 337.86 | 71.7% | 20.0% | 17.9% | 49,404 | 35,858 | −13,546 | −22,486 |
| 60% | 373.88 | 58.3% | 16.0% | 13.5% | 30,038 | 28,804 | −1,234 | −6,667 |
| 50% | 411.57 | 46.0% | 11.6% | 10.1% | 18,059 | 22,750 | +4,690 | +2,558 |

**Profit-maximising cut-off (selected on train): 453.30.** On the 300 test
loans: approval **31.3%** (94/300), bad rate **6.38%**, average PD 6.74%, EAD
241,005, income 14,460, expected loss 7,635 → **expected profit +6,825,
realized +4,619** (expected minus realized is the calibration gap on 6 defaulted
loans). Approving everybody loses money at a 6% spread against 30% bad × 45%
LGD; the scorecard's job is to find the cut where the surviving book clears the
spread. That cut is 453.3, and it costs ~69% of volume.

### Score bands (test, equal-count deciles; 1 = riskiest)

| Band | Score range | Avg PD | Actual bad rate | EAD | Expected loss | Realized profit |
|---|---|---|---|---|---|---|
| 1 | 140.8–253.9 | 81.4% | 63.3% | 166,531 | 62,085 | −33,670 |
| 2 | 258.2–296.2 | 63.0% | 50.0% | 131,347 | 36,987 | −22,795 |
| 3 | 298.1–341.1 | 49.3% | 43.3% | 104,640 | 23,637 | −17,389 |
| 4 | 341.7–368.1 | 37.3% | 43.3% | 92,290 | 15,378 | −15,424 |
| 5 | 369.3–398.8 | 28.6% | 36.7% | 86,931 | 11,254 | −8,573 |
| 6 | 399.2–429.2 | 20.9% | 23.3% | 72,131 | 6,838 | −3,159 |
| 7 | 429.5–456.7 | 15.3% | 23.3% | 120,562 | 8,195 | −4,737 |
| 8 | 457.5–492.2 | 10.6% | 13.3% | 71,217 | 3,420 | +709 |
| 9 | 494.4–541.3 | 6.0% | 0.0% | 74,167 | 1,923 | +4,450 |
| 10 | 541.6–636.7 | 2.9% | 3.3% | 72,957 | 982 | +3,805 |

Bands 1–7 lose money at a flat 6% spread; the cut-off has to sit deep into the
book. Avg PD falls monotonically across bands (81% → 3%); realized bad rate is
noisy (band 4 has the same 43.3% bad rate as band 3, band 9 has zero).

## Honest limitations

- **1,000 rows, 300 test** — every metric has wide uncertainty; no confidence
  intervals are reported. The 0.829→0.771 train/test AUC gap is a warning about
  sample size as much as about overfitting.
- **No reject inference**: the data is an accepted-loans sample; the policy's
  approved population is not the application population.
- **LGD, spread, EAD and price are assumptions**, not estimated; term structure,
  prepayment and recovery timing are ignored. Flat pricing is a simplification
  chosen to make an approval cut meaningful (risk-based pricing would make
  nearly every cut break even on paper).
- **Not a time-split / vintage test**: German Credit has no dates; the split is
  stratified random, so it says nothing about through-the-cycle stability.
- **Fairness is a policy exclusion only**: dropping age/sex/nationality does not
  remove proxies; no disparate-impact test is run.
- **Calibration drifts OOS** (ECE 2.6% → 6.2%); PDs here are fine for ranking
  and illustrative economics, not for capital or pricing without recalibration.
- The IV floor (0.02) was adopted after seeing that two weak features had wrong
  signs in the 17-feature fit; sensitivity rows show the alternatives.
- Single GBM configuration; no hyperparameter search, no ensemble.

## Reproduce

```bash
pip install -r requirements.txt        # numpy, pandas, scikit-learn, pytest
python3 scripts/download_data.py       # optional: rebuild data/german_credit.csv from UCI
python3 -m src.run_analysis            # writes results.json + 2 CSVs + SVG chart
python3 -m pytest -q                   # 34 tests
```

## Tests (34 passed)

- **Binning/WoE**: exact WoE and IV on a hand-computed two-bin table; IV ≥ 0 on
  20 random tables; rare levels merge to `OTHER`; continuous edges equal train
  quantiles; extreme/missing test values map to defined or `MISSING` bins;
  unseen categories get WoE 0.
- **Scorecard**: factor/offset formulas; +50 points doubles good:bad odds; PD
  inversion; points formula sign (riskier bin → fewer points); score equals
  scaled logit and PD equals `predict_proba`; good borrowers score higher than
  bad on the real split.
- **Metrics**: AUC/Gini, KS (perfect separation, ties give 0), Brier/log-loss,
  reliability bins, ECE on known bins.
- **Economics**: EL/income/profit formulas; cohort summarisation; cut-off
  selection maximises train expected profit, groups tied scores, approves nobody
  when all profits negative; approval-rate monotonicity of the cut-off table;
  equal-count decile bands with falling PD.
- **Results**: schema and identities (`gini = 2·auc − 1`, income = 6%·EAD,
  expected profit = income − EL), 12/5/3 feature policy, IV sorted and ≥ 0,
  points cover every kept bin, band/calibration counts, cut-off beats
  approve-all.
- **Reproducibility**: re-fitting from the raw CSV on train only reproduces the
  committed test AUC and the 453.30 cut-off; corrupting every **test** feature
  (amounts, duration, unseen checking code) leaves all bin edges, WoE, IV and
  coefficients byte-for-byte unchanged.
