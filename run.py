"""
run.py
------
One command runs the whole pipeline and drops a dated report in output/:

    python run.py

Outputs:
  - output/pool_summary_YYYY-MM-DD.xlsx   (metrics, concentration, watchlist)
  - output/delinquency_by_vintage_YYYY-MM-DD.png

This is the "automate a recurring report" piece: re-run it whenever new
tapes land and you get a fresh, dated report with no manual steps.
"""

import os
from datetime import date
import matplotlib
matplotlib.use("Agg")  # headless backend; write PNGs without a display
import matplotlib.pyplot as plt
import pandas as pd

import analytics as an

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def build_report():
    os.makedirs(OUT_DIR, exist_ok=True)
    today = date.today().isoformat()

    # 1. clean + consolidate the 12 tapes
    loans = an.clean_loans()
    print(f"Loaded {len(loans):,} loans from 12 tapes "
          f"({loans.attrs.get('duplicates_removed', 0)} duplicates removed).")

    # 2. headline metrics
    m = an.pool_metrics(loans)
    metrics_rows = [
        ("Loan count", f"{m['loan_count']:,}"),
        ("Total current UPB", f"${m['total_current_upb']:,.0f}"),
        ("WAC (%)", m["wac_pct"]),
        ("WA LTV", m["wa_ltv"]),
        ("WA FICO", m["wa_fico"]),
        ("WA loan age (mo)", m["wa_loan_age_months"]),
        ("WA DTI", m["wa_dti"]),
        ("Implied CPR (%)", m["implied_cpr_pct"]),
        ("FICO imputed (%)", m["fico_imputed_share_pct"]),
    ]
    for label, status in m["delinquency_rate_by_balance_pct"].items():
        metrics_rows.append((f"DQ by balance: {label} (%)", status))
    metrics_df = pd.DataFrame(metrics_rows, columns=["Metric", "Value"])

    # 3. concentration + watchlist
    state_conc = an.concentration(loans, by="property_state", top=8).reset_index()
    state_conc.columns = ["State", "Balance share (%)"]
    watch = an.screen_watchlist(loans)
    print(f"Watchlist: {len(watch):,} loans flagged "
          f"({watch['current_upb'].sum()/loans['current_upb'].sum()*100:.1f}% of balance).")

    # 4. write a multi-tab Excel report
    xlsx_path = os.path.join(OUT_DIR, f"pool_summary_{today}.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xl:
        metrics_df.to_excel(xl, sheet_name="Pool Metrics", index=False)
        state_conc.to_excel(xl, sheet_name="State Concentration", index=False)
        watch.to_excel(xl, sheet_name="Watchlist", index=False)
    print(f"Wrote {xlsx_path}")

    # 5. one chart: delinquency rate (by balance) across vintages
    dq_share = (loans.assign(is_dq=loans["delinquency_status"] > 0)
                .groupby("vintage")
                .apply(lambda g: (g.loc[g["is_dq"], "current_upb"].sum()
                                  / g["current_upb"].sum() * 100))
                .rename("dq_rate"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(dq_share.index.astype(int).astype(str), dq_share.values,
           color="#3b5b92")
    ax.set_title("Delinquency rate by vintage (share of balance, 30+ DPD)")
    ax.set_xlabel("Origination vintage")
    ax.set_ylabel("Delinquent balance (%)")
    for i, v in enumerate(dq_share.values):
        ax.text(i, v + 0.05, f"{v:.1f}%", ha="center", fontsize=8)
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, f"delinquency_by_vintage_{today}.png")
    fig.savefig(png_path, dpi=130)
    print(f"Wrote {png_path}")

    # 6. second chart: delinquency rate (by balance) across FICO bands
    band = an.fico_band(loans["credit_score"])
    dq_by_band = (loans.assign(band=band, is_dq=loans["delinquency_status"] > 0)
                  .groupby("band", observed=True)
                  .apply(lambda g: (g.loc[g["is_dq"], "current_upb"].sum()
                                    / g["current_upb"].sum() * 100),
                         include_groups=False)
                  .rename("dq_rate"))
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.bar(dq_by_band.index.astype(str), dq_by_band.values, color="#9c4f3b")
    ax2.set_title("Delinquency rate by FICO band (share of balance, 30+ DPD)")
    ax2.set_xlabel("FICO band")
    ax2.set_ylabel("Delinquent balance (%)")
    for i, v in enumerate(dq_by_band.values):
        ax2.text(i, v + 0.05, f"{v:.1f}%", ha="center", fontsize=8)
    fig2.tight_layout()
    png2_path = os.path.join(OUT_DIR, f"delinquency_by_fico_{today}.png")
    fig2.savefig(png2_path, dpi=130)
    print(f"Wrote {png2_path}")


if __name__ == "__main__":
    build_report()
