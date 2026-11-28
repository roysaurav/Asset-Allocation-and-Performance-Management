"""Page 1 Renderer — Historical Performance, Risk, FX & Regimes (Yearly CAD)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import calculations as calc
from .charts_page1 import (
    make_active_returns_chart,
    make_annual_returns_chart,
    make_attribution_chart,
    make_capture_chart,
    make_correlation_heatmap,
    make_drawdown_chart,
    make_econ_quadrant_scatter,
    make_econ_regime_bar_chart,
    make_funding_drag_chart,
    make_fx_cagr_decomposition_chart,
    make_info_ratio_chart,
    make_risk_return_scatter,
    make_vol_regime_bar_chart,
    make_wealth_chart,
    make_yearly_fx_contribution_chart,
)
from .tables import format_full_historical_table

# ---------------------------------------------------------------------------
# Page 1 Renderer — Historical Performance, Risk, FX & Regimes (Yearly CAD)
# ---------------------------------------------------------------------------
def render_page_1(case_source, etf_source) -> None:
    with st.sidebar:
        st.subheader(" Controls")
        period_choice = st.radio(
            "Evaluation Window",
            options=["2009–2025 (17 Full Calendar Years)", "2009–2026 YTD (Jan–Sep, 17.75 Years)"],
            index=0,
        )
        include_ytd = "2026" in period_choice

        prorate_ytd = False
        if include_ytd:
            prorate_ytd = st.checkbox("Prorate 2026 YTD Funding Rate (9/12)", value=False)

        show_underlying = st.checkbox("Show Underlying ETFs on Risk–Return Scatter", value=True)

    dataset = calc.load_and_prepare_data(
        case_study_source=case_source,
        etf_returns_source=etf_source,
        include_ytd=include_ytd,
        prorate_ytd_funding=prorate_ytd,
    )

    with st.sidebar:
        selected_portfolios = st.multiselect(
            "Portfolios to Display",
            options=dataset.all_portfolios,
            default=dataset.all_portfolios,
        )
        if not selected_portfolios:
            st.warning("Select at least one portfolio.")
            st.stop()

    selected_mixes = [p for p in selected_portfolios if p in dataset.mix_names]

    st.title("Historical Performance, Risk, FX & Regimes (Yearly CAD)")
    st.caption(
        f"Evaluation of Mix 1, Mix 2 & Mix 3 against the 70/30 Reference Portfolio • "
        f"{'2009–2026 YTD (17.75 Yrs)' if include_ytd else '2009–2025 (17 Full Calendar Years)'}"
    )

    summary_df = calc.compute_summary_metrics(dataset.yearly_df, dataset.all_portfolios, dataset.n_years_cagr)
    wealth_df, dd_df = calc.compute_wealth_and_drawdowns(dataset.yearly_df, dataset.all_portfolios)
    active_df = calc.compute_active_returns(dataset.yearly_df, dataset.mix_names)
    attrib_df = calc.compute_attribution(dataset.yearly_df, dataset.weights_df)
    asset_stats_df, corr_df = calc.compute_asset_class_stats(dataset.yearly_df, dataset.n_years_cagr)
    drag_df = calc.compute_funding_drag(dataset.yearly_df, dataset.weights_df)
    rf_geom = float((1.0 + dataset.yearly_df[calc.RF_COL]).prod() ** (1.0 / dataset.n_years_cagr) - 1.0)

    # KPI Strip
    kpi_cols = st.columns(len(dataset.all_portfolios))
    ref_cagr = summary_df.loc[calc.REFERENCE_COL, "CAGR"]
    for col, p in zip(kpi_cols, dataset.all_portfolios):
        row = summary_df.loc[p]
        gross = dataset.weights_df.loc[p].drop(calc.FUNDING_COL).sum() if p in dataset.weights_df.index else 1.0
        with col:
            st.metric(
                label=f"{p} ({gross:.0%} Gross)",
                value=f"{row['CAGR']:.2%} CAGR",
                delta="Benchmark" if p == calc.REFERENCE_COL else f"{row['CAGR'] - ref_cagr:+.2%} vs 70/30",
                delta_color="off" if p == calc.REFERENCE_COL else "normal",
            )
            st.caption(
                f"Vol: **{row['Volatility']:.2%}** | Sharpe: **{row['Sharpe Ratio']:.2f}** | "
                f"Sortino: **{row['Sortino Ratio']:.2f}** | Max DD: **{row['Max Yearly Drawdown']:.2%}**"
            )

    st.divider()

    # 1. Risk-Return Scatter, Wealth & Drawdowns
    st.plotly_chart(
        make_risk_return_scatter(summary_df, asset_stats_df, rf_geom, selected_portfolios, show_underlying=show_underlying),
        use_container_width=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(make_wealth_chart(wealth_df, selected_portfolios), use_container_width=True)
    with c2:
        st.plotly_chart(make_drawdown_chart(dd_df, selected_portfolios), use_container_width=True)

    # 2. Benchmark Evaluation vs. 70/30 Reference
    st.subheader("Benchmark Evaluation vs. 70/30 Reference")
    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(make_annual_returns_chart(dataset.yearly_df, selected_portfolios), use_container_width=True)
    with b2:
        if selected_mixes:
            st.plotly_chart(make_active_returns_chart(active_df, selected_mixes), use_container_width=True)

    if selected_mixes:
        b3, b4 = st.columns(2)
        with b3:
            st.plotly_chart(make_capture_chart(summary_df, selected_mixes), use_container_width=True)
        with b4:
            st.plotly_chart(make_info_ratio_chart(summary_df, selected_mixes), use_container_width=True)

    # 3. Risk & Return Profiles of Each Mix (Attribution & Asset Structure)
    st.subheader("Risk & Return Profiles of Each Mix (Attribution & Asset Structure)")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.plotly_chart(make_attribution_chart(attrib_df, "Weight", "Asset Weights & Leverage", "Weight (%)"), use_container_width=True)
    with a2:
        st.plotly_chart(make_attribution_chart(attrib_df, "Return Contribution", "Arithmetic Return Attribution", "Return Contrib (%)"), use_container_width=True)
    with a3:
        st.plotly_chart(make_attribution_chart(attrib_df, "Pct of Total Risk", "Euler Risk Contribution (% Vol)", "Share of Risk (%)"), use_container_width=True)

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(make_correlation_heatmap(corr_df), use_container_width=True)
    with d2:
        st.plotly_chart(make_funding_drag_chart(drag_df, dataset.mix_names), use_container_width=True)

    # 4. FX Contribution to Returns (Unhedged USD/CAD Impact)
    st.divider()
    st.subheader("FX Contribution to Returns (Unhedged USD/CAD Impact)")
    if selected_mixes:
        p1_fx = calc.compute_fx_contribution(
            dataset.yearly_df,
            dataset.weights_df,
            etf_returns_source=etf_source,
            include_ytd=include_ytd,
            n_years_cagr=dataset.n_years_cagr,
        )
        fx1, fx2 = st.columns([1.0, 1.35])
        with fx1:
            st.plotly_chart(make_fx_cagr_decomposition_chart(p1_fx, selected_mixes), use_container_width=True)
        with fx2:
            st.plotly_chart(make_yearly_fx_contribution_chart(p1_fx, selected_mixes), use_container_width=True)

        fx_disp = p1_fx.summary_df.loc[selected_mixes].copy()
        fx_disp["Unhedged USD Exposure"] = fx_disp["Unhedged USD Exposure"].map("{:.0%}".format)
        fx_disp["Total CAD CAGR"] = fx_disp["Total CAD CAGR"].map("{:.2%}".format)
        fx_disp["Local Return CAGR"] = fx_disp["Local Return CAGR"].map("{:.2%}".format)
        fx_disp["FX CAGR Contribution"] = fx_disp["FX CAGR Contribution"].map("{:+.2%}".format)
        fx_disp["FX Mean Contrib (Arith)"] = fx_disp["FX Mean Contrib (Arith)"].map("{:+.2%}".format)
        fx_disp["FX Annual Volatility"] = fx_disp["FX Annual Volatility"].map("{:.2%}".format)
        fx_disp["Vol Impact (CAD − Local)"] = fx_disp["Vol Impact (CAD − Local)"].map("{:+.2%}".format)
        st.dataframe(fx_disp, use_container_width=True)

    # 5. Economic Regimes (4 Quadrants) & Volatility Regimes (High / Low Vol)
    st.divider()
    st.subheader("Historical Economic Regimes (4-Quadrant Growth × Inflation) & Volatility Regimes")
    within_yr_vol = calc.load_within_year_realized_vol(
        etf_returns_source=etf_source,
        include_ytd=include_ytd,
    )
    p1_regimes = calc.compute_economic_and_vol_regimes(
        dataset.yearly_df, within_yr_vol, dataset.all_portfolios
    )
    st.caption(
        f"Median Thresholds — Growth (ACWI): **{p1_regimes.growth_median:.2%}** | "
        f"Inflation (DBC): **{p1_regimes.inflation_median:.2%}** | "
        f"Realized Annual Volatility (70/30): **{p1_regimes.vol_median:.2%}**"
    )

    reg_view_mode = st.radio(
        "Economic Regime Chart Metric",
        options=["Mean Annual Total Return (%)", "Mean Active Return vs. 70/30 (%)"],
        horizontal=True,
    )
    is_active_reg = "Active" in reg_view_mode

    ec1, ec2 = st.columns([1.05, 1.15])
    with ec1:
        st.plotly_chart(make_econ_quadrant_scatter(p1_regimes), use_container_width=True)
    with ec2:
        st.plotly_chart(
            make_econ_regime_bar_chart(p1_regimes, selected_portfolios, active_mode=is_active_reg),
            use_container_width=True,
        )

    vc1, vc2 = st.columns([1.05, 1.15])
    with vc1:
        st.plotly_chart(make_vol_regime_bar_chart(p1_regimes, selected_portfolios, active_mode=False), use_container_width=True)
    with vc2:
        st.plotly_chart(make_vol_regime_bar_chart(p1_regimes, selected_portfolios, active_mode=True), use_container_width=True)

    # 6. Summary Tables & CSV Downloads
    st.divider()
    st.subheader("Complete Performance, Risk & Benchmark Summary Table (Yearly)")
    st.dataframe(format_full_historical_table(summary_df.loc[selected_portfolios]), use_container_width=True)

    t1, t2 = st.columns([1.2, 1.0])
    with t1:
        st.subheader("Yearly Total Returns (CAD)")
        yr_disp = dataset.yearly_df[["Year"] + selected_portfolios + [calc.FUNDING_COL]].set_index("Year")
        st.dataframe(yr_disp.style.format("{:.2%}"), use_container_width=True)
    with t2:
        st.subheader("Underlying Asset Class Risk–Return Stats")
        ac_fmt = asset_stats_df.copy()
        ac_fmt["CAGR"] = ac_fmt["CAGR"].map("{:.2%}".format)
        ac_fmt["Arithmetic Mean"] = ac_fmt["Arithmetic Mean"].map("{:.2%}".format)
        ac_fmt["Volatility"] = ac_fmt["Volatility"].map("{:.2%}".format)
        ac_fmt["Corr vs 70/30"] = ac_fmt["Corr vs 70/30"].map("{:.2f}".format)
        st.dataframe(ac_fmt, use_container_width=True)

        st.subheader("Asset Mix Weight Schedule")
        st.dataframe(dataset.weights_df.style.format("{:.0%}"), use_container_width=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Historical Summary (CSV)",
            data=summary_df.loc[selected_portfolios].to_csv().encode("utf-8"),
            file_name="historical_performance_risk_yearly.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "Download Yearly Returns (CSV)",
            data=yr_disp.to_csv().encode("utf-8"),
            file_name="yearly_portfolio_returns_cad.csv",
            mime="text/csv",
        )
