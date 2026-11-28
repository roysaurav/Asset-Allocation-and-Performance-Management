"""CLI entrypoint for the Portfolio Analytics Engine.

All implementation modules live under the `calculations/` package.
"""

from __future__ import annotations

from calculations import (
    REFERENCE_PROXY_COL,
    compute_summary_metrics,
    load_and_prepare_data,
    load_monthly_factor_dataset,
    run_decision_tree_suite,
)

if __name__ == "__main__":
    ds = load_and_prepare_data(include_ytd=False)
    print("=== PAGE 1: PERFORMANCE & RISK SUMMARY (2009–2025, Yearly CAD) ===")
    summary = compute_summary_metrics(ds.yearly_df, ds.all_portfolios, ds.n_years_cagr)
    print(
        summary[
            ["CAGR", "Volatility", "Sharpe Ratio", "Sortino Ratio", "Max Yearly Drawdown", "Active CAGR", "Tracking Error"]
        ].to_string(float_format=lambda x: f"{x:.4f}")
    )

    print("\n=== PAGE 2: DECISION TREE BUCKET FORECASTS (1M / 3M / 6M, Lookback 2010-01-31 to 2026-09-30) ===")
    mo_ds = load_monthly_factor_dataset()
    for target in ["Mix 1", "Mix 2", "Mix 3", REFERENCE_PROXY_COL]:
        suite = run_decision_tree_suite(
            mo_ds,
            target_name=target,
            lookback_start="2010-01-31",
            lookback_end="2026-09-30",
        )
        print(f"\n--- {target} ---")
        cols = [
            "Horizon",
            "Predicted Bucket",
            "Expected Return (Prob-Wt)",
            "Top Bucket Confidence",
            "OOS Exact Accuracy",
            "OOS Within ±1 Bucket",
            "OOS Directional Hit Rate",
            "Top Driving Factor",
        ]
        print(suite.horizon_summary_df[cols].to_string(index=False))
