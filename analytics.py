"""
analytics.py
------------
Core analytics for the loan-level credit pool:

  1. clean_loans()      -> read every raw tape, standardize, fix types, dedupe
  2. pool_metrics()     -> balance-weighted credit metrics for the pool
  3. screen_watchlist() -> flag loans that breach risk rules

The headline metrics (WAC, WALA, WA LTV, WA FICO, delinquency rate) are the
standard first read on a mortgage pool's credit profile.
"""

import glob
import os
import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")

# Maps every column-name variant the 12 files throw at us back to one
# canonical name. This is the heart of consolidating heterogeneous feeds.
COLUMN_MAP = {
    "loan_id": "loan_id",
    "vintage": "vintage",
    "orig_upb": "orig_upb",
    "current_upb": "current_upb", "curr_balance": "current_upb",
    "note_rate": "note_rate", "interest_rate": "note_rate",
    "orig_ltv": "orig_ltv",
    "credit_score": "credit_score", "fico": "credit_score",
    "orig_term": "orig_term",
    "loan_age": "loan_age",
    "dti": "dti",
    "property_state": "property_state", "state": "property_state",
    "occupancy": "occupancy",
    "loan_purpose": "loan_purpose",
    "delinquency_status": "delinquency_status",
    "first_payment_date": "first_payment_date",
}

# Delinquency status code -> human label
DQ_LABELS = {0: "Current", 1: "30 DPD", 2: "60 DPD", 3: "90+ DPD"}


def _canonical_columns(df):
    """Lower/strip headers, then remap every known variant to one name."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    df = df.rename(columns={k.lower(): v for k, v in COLUMN_MAP.items()})
    return df


def _to_number(series):
    """Coerce '$320,000', ' 5.4 ', '0.054' etc. into clean floats."""
    if series.dtype.kind in "biufc":          # already numeric
        return series.astype(float)
    cleaned = (series.astype(str)
                     .str.replace(r"[$,]", "", regex=True)
                     .str.strip())
    return pd.to_numeric(cleaned, errors="coerce")


def clean_loans(raw_dir=RAW_DIR):
    """Read all CSVs in raw_dir and return one clean, consolidated DataFrame."""
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSVs in {raw_dir}. Run generate_data.py first.")

    frames = []
    for f in files:
        df = _canonical_columns(pd.read_csv(f))
        df["source_file"] = os.path.basename(f)
        frames.append(df)
    loans = pd.concat(frames, ignore_index=True)

    # --- type coercion -------------------------------------------------
    for col in ["orig_upb", "current_upb", "note_rate", "orig_ltv",
                "credit_score", "orig_term", "loan_age", "dti",
                "delinquency_status", "vintage"]:
        if col in loans.columns:
            loans[col] = _to_number(loans[col])

    # Some files store the rate as a decimal (0.054) instead of percent (5.4).
    # Normalize everything to PERCENT: anything < 1 is assumed decimal.
    loans["note_rate"] = np.where(loans["note_rate"] < 1,
                                  loans["note_rate"] * 100,
                                  loans["note_rate"])

    # --- standardize categoricals -------------------------------------
    loans["property_state"] = (loans["property_state"].astype(str)
                                                       .str.strip()
                                                       .str.upper())

    # --- dates (only some files have them) ----------------------------
    if "first_payment_date" in loans.columns:
        loans["first_payment_date"] = pd.to_datetime(
            loans["first_payment_date"], errors="coerce")

    # --- missing values -----------------------------------------------
    # Drop loans with no balance or no rate (can't weight them).
    loans = loans.dropna(subset=["current_upb", "note_rate"])
    # Fill missing FICO with the pool median so the loan still counts,
    # and flag it so the imputation is transparent, never hidden.
    loans["fico_imputed"] = loans["credit_score"].isna()
    median_fico = loans["credit_score"].median()
    loans["credit_score"] = loans["credit_score"].fillna(median_fico)

    # --- dedupe on loan_id --------------------------------------------
    before = len(loans)
    loans = loans.drop_duplicates(subset="loan_id", keep="first")
    loans.attrs["duplicates_removed"] = before - len(loans)

    loans["delinquency_status"] = loans["delinquency_status"].astype(int)
    return loans.reset_index(drop=True)


def _wavg(values, weights):
    """Balance-weighted average, ignoring any NaNs in values."""
    mask = values.notna()
    return np.average(values[mask], weights=weights[mask])


def pool_metrics(loans):
    """Return a dict of headline, balance-weighted pool metrics."""
    w = loans["current_upb"]
    total_upb = w.sum()

    # Delinquency rate by balance, split into buckets.
    dq_by_balance = (loans.groupby("delinquency_status")["current_upb"].sum()
                     / total_upb)
    dq = {DQ_LABELS[k]: round(100 * float(dq_by_balance.get(k, 0.0)), 2)
          for k in [0, 1, 2, 3]}

    return {
        "loan_count": int(len(loans)),
        "total_current_upb": round(float(total_upb), 0),
        "wac_pct": round(_wavg(loans["note_rate"], w), 3),          # wtd avg coupon
        "wa_ltv": round(_wavg(loans["orig_ltv"], w), 1),           # wtd avg LTV
        "wa_fico": round(_wavg(loans["credit_score"], w), 0),      # wtd avg FICO
        "wa_loan_age_months": round(_wavg(loans["loan_age"], w), 1),  # WALA
        "wa_dti": round(_wavg(loans["dti"], w), 1),
        "implied_cpr_pct": round(float(np.average(
            implied_cpr(loans)[loans["loan_age"] >= 6],
            weights=w[loans["loan_age"] >= 6])) * 100, 2),  # seasoned only
        "delinquency_rate_by_balance_pct": dq,
        "fico_imputed_share_pct": round(100 * loans["fico_imputed"].mean(), 2),
    }


def concentration(loans, by="property_state", top=5):
    """Top-N concentration by balance share (geographic/vintage risk)."""
    share = (loans.groupby(by)["current_upb"].sum()
             / loans["current_upb"].sum() * 100).round(2)
    return share.sort_values(ascending=False).head(top)


def implied_cpr(loans):
    """
    Implied annualized prepayment speed (CPR) from a single snapshot.

    Compare each loan's actual current balance to its SCHEDULED amortized
    balance at the same age, treat the shortfall as a constant monthly
    prepayment rate (SMM), and annualize: CPR = 1 - (1 - SMM)^12.

    Note: a true CPR uses month-over-month performance data. This is a
    snapshot-implied, constant-rate approximation, suitable for a quick
    read rather than a substitute for a real prepayment series.
    """
    mr = loans["note_rate"] / 100 / 12
    N = loans["orig_term"].astype(float)
    age = loans["loan_age"].astype(float).clip(lower=1)
    sched_frac = ((1 + mr) ** N - (1 + mr) ** age) / ((1 + mr) ** N - 1)
    sched_bal = loans["orig_upb"] * sched_frac
    ratio = (loans["current_upb"] / sched_bal).clip(upper=1.0)  # >1 => no prepay
    smm = 1 - ratio ** (1 / age)
    cpr = 1 - (1 - smm) ** 12
    # Cap at a sane ceiling; the snapshot approximation is noisy for very
    # low-seasoning loans, so we also floor seasoning at the pool level.
    return cpr.clip(lower=0, upper=0.60).fillna(0)


def fico_band(series):
    """Bucket FICO scores into standard credit bands."""
    bins = [0, 660, 700, 740, 780, 851]
    labels = ["<660", "660-699", "700-739", "740-779", "780+"]
    return pd.cut(series, bins=bins, labels=labels, right=False)


def screen_watchlist(loans, ltv_max=80, fico_min=680):
    """
    Flag loans that breach simple credit rules. The thresholds are
    parameters and can be tuned.

      - high leverage: orig_ltv above ltv_max
      - weak borrower: credit_score below fico_min
      - delinquent:    any status > 0

    A loan lands on the watchlist if it is delinquent OR breaches BOTH
    leverage and borrower-quality screens.
    """
    high_ltv = loans["orig_ltv"] > ltv_max
    weak_fico = loans["credit_score"] < fico_min
    delinquent = loans["delinquency_status"] > 0

    flagged = loans[delinquent | (high_ltv & weak_fico)].copy()
    flagged["flag_reason"] = np.select(
        [delinquent[flagged.index],
         (high_ltv & weak_fico)[flagged.index]],
        ["Delinquent", "High LTV + Low FICO"],
        default="Review",
    )
    cols = ["loan_id", "source_file", "property_state", "current_upb",
            "note_rate", "orig_ltv", "credit_score",
            "delinquency_status", "flag_reason"]
    return flagged[cols].sort_values("current_upb", ascending=False)
