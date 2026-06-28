"""
generate_data.py
----------------
Creates 12 synthetic loan-tape CSV files in data/raw/.

The field layout is modeled on the Freddie Mac Single-Family Loan-Level
Dataset (origination + monthly performance fields). The DATA is synthetic,
but the SCHEMA and metrics that consume it are real. Each of the 12 files
represents a different "servicer feed" and is deliberately messy in a
different way (different column names, date formats, missing values,
duplicates, percent-vs-decimal rates), so that clean_loans() in
analytics.py has real cleaning work to do.

Twelve files simulate consolidating multiple servicer feeds into one
standardized dataset.
"""

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)  # fixed seed => reproducible output
RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")

US_STATES = ["CA", "TX", "FL", "NY", "NJ", "IL", "AZ", "GA", "NC", "WA",
             "CO", "MI", "OH", "PA", "VA", "MA"]

# Each tuple = (servicer label, n_loans, "mess style" applied to that file)
FILES = [
    ("svc_alpha",   1200, "clean"),
    ("svc_bravo",    900, "pct_rates"),
    ("svc_charlie", 1100, "renamed_cols"),
    ("svc_delta",    700, "slash_dates"),
    ("svc_echo",    1000, "missing_fico"),
    ("svc_foxtrot",  850, "whitespace_states"),
    ("svc_golf",    1300, "dupes"),
    ("svc_hotel",    600, "mixed_case_cols"),
    ("svc_india",    950, "string_balances"),
    ("svc_juliet",  1050, "pct_rates"),
    ("svc_kilo",     800, "missing_fico"),
    ("svc_lima",     750, "dupes"),
]


def _base_pool(n, servicer):
    """Build one clean pool of n loans with realistic distributions."""
    orig_year = RNG.integers(2018, 2024, size=n)
    orig_upb = RNG.normal(320_000, 110_000, size=n).clip(60_000, 1_200_000).round(0)
    note_rate = RNG.normal(5.4, 1.1, size=n).clip(2.5, 9.5).round(3)   # percent
    orig_term = RNG.choice([180, 360], size=n, p=[0.18, 0.82])
    loan_age = RNG.integers(1, 84, size=n)

    # Current balance is built from a real amortization schedule MINUS modeled
    # prepayment, so analytics.implied_cpr() can recover a sensible speed.
    mr = note_rate / 100 / 12                       # monthly rate
    N = orig_term.astype(float)
    age = loan_age.astype(float)
    sched_frac = ((1 + mr) ** N - (1 + mr) ** age) / ((1 + mr) ** N - 1)
    sched_bal = orig_upb * sched_frac               # scheduled remaining balance
    # higher note rate => more refi incentive => faster prepay (classic)
    cpr_true = np.clip(
        RNG.normal(7 + np.clip(note_rate - 4.5, 0, None) * 2.5, 3.5), 1, 45) / 100
    smm = 1 - (1 - cpr_true) ** (1 / 12)            # monthly mortality
    survival = (1 - smm) ** age                     # fraction not yet prepaid
    current_upb = (sched_bal * survival).round(0).clip(1000, orig_upb)
    orig_ltv = RNG.normal(74, 12, size=n).clip(35, 97).round(0)
    fico = RNG.normal(742, 45, size=n).clip(580, 830).round(0)
    orig_term = RNG.choice([180, 360], size=n, p=[0.18, 0.82])
    loan_age = RNG.integers(1, 84, size=n)
    dti = RNG.normal(36, 9, size=n).clip(8, 55).round(0)
    state = RNG.choice(US_STATES, size=n)
    occupancy = RNG.choice(["P", "I", "S"], size=n, p=[0.85, 0.10, 0.05])
    purpose = RNG.choice(["P", "C", "R"], size=n, p=[0.55, 0.30, 0.15])

    # Delinquency status: 0=current, 1=30dpd, 2=60dpd, 3=90+dpd.
    # Worse credit and higher LTV => higher delinquency probability.
    risk = (orig_ltv - 74) / 40 + (742 - fico) / 120
    p3 = (0.012 + 0.03 * risk.clip(0, None))
    p2 = (0.015 + 0.02 * risk.clip(0, None))
    p1 = (0.030 + 0.03 * risk.clip(0, None))
    dq = np.empty(n, dtype=int)
    for i in range(n):
        r = RNG.random()
        if r < p3[i]:
            dq[i] = 3
        elif r < p3[i] + p2[i]:
            dq[i] = 2
        elif r < p3[i] + p2[i] + p1[i]:
            dq[i] = 1
        else:
            dq[i] = 0

    code = servicer.split("_")[-1][:3].upper()   # ALP, BRA, CHA, ... (unique per file)
    loan_id = [f"{code}{orig_year[i]}{i:05d}" for i in range(n)]

    return pd.DataFrame({
        "loan_id": loan_id,
        "vintage": orig_year,
        "orig_upb": orig_upb,
        "current_upb": current_upb,
        "note_rate": note_rate,
        "orig_ltv": orig_ltv,
        "credit_score": fico,
        "orig_term": orig_term,
        "loan_age": loan_age,
        "dti": dti,
        "property_state": state,
        "occupancy": occupancy,
        "loan_purpose": purpose,
        "delinquency_status": dq,
    })


def _make_messy(df, style):
    """Apply a file-specific transformation so each feed is messy differently."""
    df = df.copy()

    if style == "pct_rates":
        # store rate as a decimal string like "0.054" instead of 5.4
        df["note_rate"] = (df["note_rate"] / 100).round(5).astype(str)

    if style == "renamed_cols":
        df = df.rename(columns={
            "credit_score": "FICO",
            "note_rate": "interest_rate",
            "current_upb": "curr_balance",
            "property_state": "state",
        })

    if style == "slash_dates":
        # add a first_payment_date column in M/D/YYYY text form
        months = RNG.integers(1, 13, size=len(df))
        years = df["vintage"].values
        df["first_payment_date"] = [f"{m}/1/{y}" for m, y in zip(months, years)]

    if style == "missing_fico":
        idx = RNG.choice(df.index, size=int(len(df) * 0.08), replace=False)
        df.loc[idx, "credit_score"] = np.nan

    if style == "whitespace_states":
        df["property_state"] = df["property_state"].apply(
            lambda s: RNG.choice([f" {s} ", s.lower(), s]))

    if style == "dupes":
        dupes = df.sample(frac=0.05, random_state=1)
        df = pd.concat([df, dupes], ignore_index=True)

    if style == "mixed_case_cols":
        df.columns = [c.upper() if RNG.random() > 0.5 else c.title()
                      for c in df.columns]

    if style == "string_balances":
        # balances arrive as strings with commas and $ signs
        df["current_upb"] = df["current_upb"].apply(
            lambda x: f"${x:,.0f}")

    return df


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    for servicer, n, style in FILES:
        df = _make_messy(_base_pool(n, servicer), style)
        path = os.path.join(RAW_DIR, f"{servicer}.csv")
        df.to_csv(path, index=False)
        print(f"wrote {path:<45} rows={len(df):>5}  style={style}")
    print("\nDone. 12 raw loan tapes in data/raw/.")


if __name__ == "__main__":
    main()
