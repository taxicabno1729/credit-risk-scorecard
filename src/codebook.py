"""Human-readable labels for the UCI German Credit (Statlog) codes.

Source: UCI Machine Learning Repository, Statlog (German Credit Data).
The modelling frame uses the raw codes; these labels are for reports only.
"""
from __future__ import annotations

CODEBOOK: dict[str, dict[str, str]] = {
    "checking_status": {
        "A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM",
        "A14": "no checking account",
    },
    "credit_history": {
        "A30": "no credits / all paid", "A31": "all credits at bank paid",
        "A32": "existing credits paid duly", "A33": "past delay",
        "A34": "critical account",
    },
    "purpose": {
        "A40": "new car", "A41": "used car", "A42": "furniture/equipment",
        "A43": "radio/TV", "A44": "domestic appliances", "A45": "repairs",
        "A46": "education", "A47": "vacation", "A48": "retraining",
        "A49": "business", "A410": "other",
    },
    "savings_status": {
        "A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM",
        "A64": ">= 1000 DM", "A65": "unknown/none",
    },
    "employment_since": {
        "A71": "unemployed", "A72": "< 1 year", "A73": "1-4 years",
        "A74": "4-7 years", "A75": ">= 7 years",
    },
    "personal_status": {
        "A91": "male: divorced/separated", "A92": "female: div/sep/married",
        "A93": "male: single", "A94": "male: married/widowed",
    },
    "other_parties": {
        "A101": "none", "A102": "co-applicant", "A103": "guarantor",
    },
    "property": {
        "A121": "real estate", "A122": "building society / life insurance",
        "A123": "car or other", "A124": "unknown/none",
    },
    "other_payment_plans": {
        "A141": "bank", "A142": "stores", "A143": "none",
    },
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {
        "A171": "unemployed/unskilled non-resident",
        "A172": "unskilled resident",
        "A173": "skilled employee/official",
        "A174": "highly qualified/manager",
    },
    "telephone": {"A191": "none", "A192": "yes (registered)"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

FIELD_NOTES: dict[str, str] = {
    "duration_months": "loan duration in months",
    "credit_amount": "loan amount in DM",
    "installment_rate": "installment as % of disposable income (1-4)",
    "residence_since": "years at current residence (1-4)",
    "age_years": "applicant age in years (excluded: fair lending)",
    "existing_credits": "number of existing credits at this bank",
    "num_dependents": "number of people liable for",
    "default": "1 = default/bad, 0 = repaid/good",
}


def label(feature: str, value) -> str:
    """Readable label for a code; falls back to the raw value."""
    v = str(value)
    return CODEBOOK.get(feature, {}).get(v, v)
