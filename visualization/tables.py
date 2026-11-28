"""DataFrame formatting helpers for Streamlit tables."""

from __future__ import annotations

import pandas as pd

import calculations as calc

# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def format_full_historical_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    display = pd.DataFrame(index=summary_df.index)
    display["Cumulative Return"] = summary_df["Cumulative Return"].map("{:.1%}".format)
    display["Ending Wealth ($100)"] = summary_df["Ending Wealth ($100)"].map("${:,.2f}".format)
    display["CAGR"] = summary_df["CAGR"].map("{:.2%}".format)
    display["Arithmetic Mean"] = summary_df["Arithmetic Mean"].map("{:.2%}".format)
    display["Annual Volatility"] = summary_df["Volatility"].map("{:.2%}".format)
    display["Downside Dev (0%)"] = summary_df["Downside Dev (0%)"].map("{:.2%}".format)
    display["Sharpe Ratio"] = summary_df["Sharpe Ratio"].map("{:.2f}".format)
    display["Sortino Ratio"] = summary_df["Sortino Ratio"].map("{:.2f}".format)
    display["Max Yearly Drawdown"] = summary_df["Max Yearly Drawdown"].map("{:.2%}".format)
    display["Calmar Ratio"] = summary_df["Calmar Ratio"].map("{:.2f}".format)
    display["Active CAGR vs 70/30"] = summary_df["Active CAGR"].map(lambda x: "—" if x == 0 else f"{x:+.2%}")
    display["Tracking Error"] = summary_df["Tracking Error"].map(lambda x: "—" if x == 0 else f"{x:.2%}")
    display["Information Ratio"] = summary_df["Info Ratio (Arith)"].map(lambda x: "—" if pd.isna(x) else f"{x:+.2f}")
    display["Correlation vs 70/30"] = summary_df["Correlation"].map("{:.2f}".format)
    display["Beta vs 70/30"] = summary_df["Beta vs 70/30"].map("{:.2f}".format)
    display["Jensen's Alpha"] = summary_df["Jensen Alpha"].map(lambda x: "—" if x == 0 else f"{x:+.2%}")
    display["Up / Down Capture"] = [
        "—" if idx == calc.REFERENCE_COL else f"{row['Upside Capture']:.1%} / {row['Downside Capture']:.1%}"
        for idx, row in summary_df.iterrows()
    ]
    display["Outperform Years %"] = summary_df["Outperform Years Pct"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
    display["Best Year"] = summary_df["Best Year"]
    display["Worst Year"] = summary_df["Worst Year"]
    display["Positive Years"] = summary_df["Positive Years"]
    return display.T


def format_horizon_summary_table(suite: calc.DecisionTreeSuiteResult) -> pd.DataFrame:
    df = suite.horizon_summary_df.copy()
    disp = pd.DataFrame(
        {
            "Horizon": df["Horizon"],
            "As-Of Date": df["As-Of Date"],
            "Predicted Bucket": df["Predicted Bucket"],
            "Expected Return (Prob-Wt)": df["Expected Return (Prob-Wt)"].map("{:+.2%}".format),
            "Top Bucket Confidence": df["Top Bucket Confidence"].map("{:.1%}".format),
            "OOS Exact Accuracy": df["OOS Exact Accuracy"].map("{:.1%}".format),
            "OOS Within ±1 Bucket": df["OOS Within ±1 Bucket"].map("{:.1%}".format),
            "OOS Directional Hit Rate": df["OOS Directional Hit Rate"].map("{:.1%}".format),
            "OOS Balanced Accuracy": df["OOS Balanced Accuracy"].map("{:.1%}".format),
            "OOS MAE": df["OOS MAE (vs Actual)"].map("{:.2%}".format),
            "Train / Test Months": df["Train / Test Months"],
            "Top Driving Factor": df["Top Driving Factor"],
            "Post-Lookback Realized": df["Realized Post-Lookback"],
        }
    )
    return disp.set_index("Horizon")
