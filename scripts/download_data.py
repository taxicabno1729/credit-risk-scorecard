#!/usr/bin/env python3
"""Rebuild data/german_credit.csv from the UCI Statlog (German Credit) raw file.

Source: https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data
1,000 rows, 20 mixed-type application features, target: 1 = good, 2 = bad credit.
UCI encodes class 1 = good / 2 = bad; we map 2 -> default = 1.

    python3 scripts/download_data.py            # uses /tmp/german.data, downloads if absent
    python3 scripts/download_data.py --raw path/to/german.data
"""
from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment_since", "installment_rate",
    "personal_status", "other_parties", "residence_since", "property",
    "age_years", "other_payment_plans", "housing", "existing_credits",
    "job", "num_dependents", "telephone", "foreign_worker", "class",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/tmp/german.data")
    ap.add_argument("--out", default="data/german_credit.csv")
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)

    rows = []
    for line in raw.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != len(COLUMNS):
            raise SystemExit(f"unexpected row shape ({len(parts)}): {line[:60]}")
        row = dict(zip(COLUMNS, parts))
        row["default"] = 1 if row.pop("class") == "2" else 0
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_default = sum(r["default"] for r in rows)
    print(f"wrote {out}: {len(rows)} rows, {n_default} defaults ({n_default / len(rows):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
