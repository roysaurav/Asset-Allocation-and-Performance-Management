"""Multi-Page Interactive Streamlit Dashboard — Asset Mix Lab.

Page 1: Historical Performance, Risk, Attribution, FX & Regimes (Yearly CAD)
Page 2: Decision Tree Return-Bucket Forecast (-6%, -3%, 0%, +3%, +6%) for 1M, 3M & 6M Horizons

Run locally:
    streamlit run visualization.py

Requires `calculations.py` in the same directory along with:
    - Case Study.xlsx
    - etf_monthly_and_yearly_total_returns.xlsx
(or upload both Excel workbooks directly via the sidebar).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import calculations as calc


# ---------------------------------------------------------------------------
# Color Palettes & Layout Helpers
# ---------------------------------------------------------------------------
PORTFOLIO_COLORS: Dict[str, str] = {
    "Mix 1": "#2563eb",
    "Mix 2": "#059669",
    "Mix 3": "#d97706",
    calc.REFERENCE_COL: "#0f172a",
    calc.REFERENCE_PROXY_COL: "#0f172a",
}

ASSET_COLORS: Dict[str, str] = {
    "Government Bond": "#3b82f6",
    "Public Equities": "#10b981",
    "Commodity": "#f59e0b",
    "Alternatives": "#8b5cf6",
    "Real Estate": "#ec4899",
    "Cash and Funding": "#64748b",
}

BUCKET_COLORS: Dict[int, str] = {
    -6: "#dc2626",  # Deep Red
    -3: "#f97316",  # Coral / Orange
    0: "#64748b",   # Slate Neutral
    3: "#10b981",   # Emerald
    6: "#047857",   # Deep Forest Green
}

FACTOR_GROUP_COLORS: Dict[str, str] = {
    "FX Factors": "#2563eb",
    "Momentum Factors": "#059669",
    "Volatility, Drawdown & Macro": "#d97706",
}

HORIZON_COLORS: Dict[int, str] = {
    1: "#2563eb",
    3: "#059669",
    6: "#7c3aed",
}


def _apply_clean_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 400,
    legend_horizontal: bool = True,
) -> go.Figure:
    """Apply consistent executive styling to all Plotly figures."""
    legend_cfg = (
        dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title=None)
        if legend_horizontal
        else dict(title=None)
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0f172a")),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        template="plotly_white",
        legend=legend_cfg,
        hovermode="closest",
        margin=dict(l=55, r=25, t=65, b=50),
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eef2f6", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef2f6", zeroline=True, zerolinecolor="#cbd5e1")
    return fig


# ---------------------------------------------------------------------------
# Plotly Chart Builders — Page 1 (Yearly CAD)
# ---------------------------------------------------------------------------
def make_risk_return_scatter(
    summary_df: pd.DataFrame,
    asset_stats_df: pd.DataFrame,
    rf_geom: float,
    selected_portfolios: List[str],
    show_underlying: bool = True,
) -> go.Figure:
    """Risk-Return scatter plot (CAGR vs. Yearly Volatility) with iso-Sharpe contours."""
    fig = go.Figure()

    vols = [summary_df.loc[p, "Volatility"] * 100 for p in selected_portfolios]
    cagrs = [summary_df.loc[p, "CAGR"] * 100 for p in selected_portfolios]
    if show_underlying:
        vols += (asset_stats_df["Volatility"] * 100).tolist()
        cagrs += (asset_stats_df["CAGR"] * 100).tolist()

    x_min, x_max = max(0.0, min(vols) - 1.5), max(vols) + 2.0
    y_min, y_max = min(0.0, min(cagrs) - 1.5), max(cagrs) + 2.2

    rf_pct = rf_geom * 100.0
    x_grid = np.linspace(x_min, x_max, 100)
    for sr in [0.6, 0.8, 1.0]:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=rf_pct + sr * x_grid,
                mode="lines",
                line=dict(color="#cbd5e1", width=1.2, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        lx = min(x_max - 0.6, (y_max - 0.5 - rf_pct) / sr)
        if x_min < lx <= x_max:
            fig.add_annotation(
                x=lx, y=rf_pct + sr * lx, text=f"Sharpe {sr:.1f}",
                showarrow=False, font=dict(size=10, color="#64748b"), yshift=8,
            )

    if calc.REFERENCE_COL in summary_df.index:
        fig.add_vline(x=summary_df.loc[calc.REFERENCE_COL, "Volatility"] * 100, line_dash="dash", line_color="#94a3b8", line_width=1.1)
        fig.add_hline(y=summary_df.loc[calc.REFERENCE_COL, "CAGR"] * 100, line_dash="dash", line_color="#94a3b8", line_width=1.1)

    if show_underlying:
        fig.add_trace(
            go.Scatter(
                x=asset_stats_df["Volatility"] * 100,
                y=asset_stats_df["CAGR"] * 100,
                mode="markers+text",
                name="Underlying Assets",
                text=[f"{idx} ({row['ETF Proxy']})" for idx, row in asset_stats_df.iterrows()],
                textposition="top center",
                textfont=dict(size=10, color="#64748b"),
                marker=dict(symbol="diamond", size=9, color="#94a3b8", opacity=0.8),
                hovertemplate="<b>%{text}</b><br>CAGR: %{y:.2f}%<br>Vol: %{x:.2f}%<extra></extra>",
            )
        )

    for p in selected_portfolios:
        row = summary_df.loc[p]
        is_ref = p == calc.REFERENCE_COL
        fig.add_trace(
            go.Scatter(
                x=[row["Volatility"] * 100],
                y=[row["CAGR"] * 100],
                mode="markers+text",
                name=p,
                text=[p],
                textposition="top center",
                textfont=dict(size=11, color=PORTFOLIO_COLORS.get(p, "#1e293b")),
                marker=dict(
                    symbol="star" if is_ref else "circle",
                    size=18 if is_ref else 14,
                    color=PORTFOLIO_COLORS.get(p, "#334155"),
                    line=dict(color="white", width=1.5),
                ),
                customdata=[[row["Sharpe Ratio"], row["Sortino Ratio"], row["Max Yearly Drawdown"] * 100, row["Active CAGR"] * 100]],
                hovertemplate=(
                    f"<b>{p}</b><br>CAGR: %{{y:.2f}}%<br>Vol: %{{x:.2f}}%<br>"
                    "Sharpe: %{customdata[0]:.2f} | Sortino: %{customdata[1]:.2f}<br>"
                    "Max Yearly DD: %{customdata[2]:.2f}%<br>"
                    "Active CAGR vs 70/30: %{customdata[3]:+.2f}%<extra></extra>"
                ),
            )
        )

    _apply_clean_layout(
        fig,
        title="Risk–Return Profile: Asset Mixes vs. 70/30 Reference (Yearly CAD)",
        xaxis_title="Annualized Volatility — Yearly Std. Dev. (%)",
        yaxis_title="Annualized Total Return — CAGR (%)",
        height=470,
    )
    fig.update_xaxes(range=[x_min, x_max], ticksuffix="%")
    fig.update_yaxes(range=[y_min, y_max], ticksuffix="%")
    return fig


def make_wealth_chart(wealth_df: pd.DataFrame, selected_portfolios: List[str]) -> go.Figure:
    """Cumulative growth of $100 CAD (yearly rebalanced)."""
    fig = go.Figure()
    for p in selected_portfolios:
        is_ref = p == calc.REFERENCE_COL
        fig.add_trace(
            go.Scatter(
                x=wealth_df["Year"],
                y=wealth_df[p],
                mode="lines+markers",
                name=p,
                line=dict(color=PORTFOLIO_COLORS.get(p, "#334155"), width=3.0 if is_ref else 2.4, dash="dash" if is_ref else "solid"),
                marker=dict(size=5),
                hovertemplate=f"<b>{p}</b><br>%{{x}}: $%{{y:.2f}}<extra></extra>",
            )
        )
    _apply_clean_layout(fig, "Cumulative Growth of $100 CAD (Yearly Rebalanced)", "Year", "Portfolio Value (CAD)", height=390)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickprefix="$")
    return fig


def make_drawdown_chart(dd_df: pd.DataFrame, selected_portfolios: List[str]) -> go.Figure:
    """Yearly peak-to-trough drawdowns."""
    fig = go.Figure()
    for p in selected_portfolios:
        is_ref = p == calc.REFERENCE_COL
        fig.add_trace(
            go.Scatter(
                x=dd_df["Year"],
                y=dd_df[p] * 100.0,
                mode="lines+markers",
                name=p,
                line=dict(color=PORTFOLIO_COLORS.get(p, "#334155"), width=2.6 if is_ref else 2.2, dash="dash" if is_ref else "solid"),
                marker=dict(size=5),
                hovertemplate=f"<b>{p}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            )
        )
    _apply_clean_layout(fig, "Yearly Peak-to-Trough Drawdowns (%)", "Year", "Drawdown (%)", height=390)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_annual_returns_chart(yearly_df: pd.DataFrame, selected_portfolios: List[str]) -> go.Figure:
    """Grouped bar chart of yearly total returns."""
    fig = go.Figure()
    for p in selected_portfolios:
        fig.add_trace(
            go.Bar(
                x=yearly_df["Year"],
                y=yearly_df[p] * 100.0,
                name=p,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                hovertemplate=f"<b>{p}</b><br>%{{x}}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    _apply_clean_layout(fig, "Yearly Total Returns (CAD, %)", "Year", "Annual Return (%)", height=400)
    fig.update_layout(barmode="group", hovermode="x unified")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_active_returns_chart(active_df: pd.DataFrame, selected_mixes: List[str]) -> go.Figure:
    """Grouped bar chart of annual active returns (Mix minus 70/30 Reference)."""
    fig = go.Figure()
    for m in selected_mixes:
        fig.add_trace(
            go.Bar(
                x=active_df["Year"],
                y=active_df[m] * 100.0,
                name=f"{m} − 70/30",
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                hovertemplate=f"<b>{m} Active</b><br>%{{x}}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    _apply_clean_layout(fig, "Annual Active Returns vs. 70/30 Reference (%)", "Year", "Active Return (%)", height=400)
    fig.update_layout(barmode="group", hovermode="x unified")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_capture_chart(summary_df: pd.DataFrame, selected_mixes: List[str]) -> go.Figure:
    """Grouped bar chart comparing Upside vs. Downside Capture vs. 70/30 Reference."""
    fig = go.Figure()
    up_vals = [summary_df.loc[m, "Upside Capture"] * 100.0 for m in selected_mixes]
    dn_vals = [summary_df.loc[m, "Downside Capture"] * 100.0 for m in selected_mixes]

    fig.add_trace(
        go.Bar(
            x=selected_mixes, y=up_vals, name="Upside Capture", marker_color="#10b981",
            text=[f"{v:.1f}%" for v in up_vals], textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=selected_mixes, y=dn_vals, name="Downside Capture", marker_color="#ef4444",
            text=[f"{v:.1f}%" for v in dn_vals], textposition="outside",
        )
    )
    fig.add_hline(y=100, line_dash="dash", line_color="#64748b", annotation_text="70/30 Benchmark (100%)")
    _apply_clean_layout(fig, "Upside vs. Downside Capture Ratio (vs. 70/30)", "Portfolio Mix", "Capture Ratio (%)", height=380)
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%", range=[0, max(up_vals + dn_vals + [115]) * 1.18])
    return fig


def make_info_ratio_chart(summary_df: pd.DataFrame, selected_mixes: List[str]) -> go.Figure:
    """Bar chart comparing Active CAGR, Tracking Error, and Information Ratio."""
    fig = go.Figure()
    active_cagr = [summary_df.loc[m, "Active CAGR"] * 100.0 for m in selected_mixes]
    te = [summary_df.loc[m, "Tracking Error"] * 100.0 for m in selected_mixes]
    ir = [summary_df.loc[m, "Info Ratio (Arith)"] for m in selected_mixes]

    fig.add_trace(
        go.Bar(
            x=selected_mixes, y=active_cagr, name="Active CAGR (%)",
            marker_color=[PORTFOLIO_COLORS.get(m, "#334155") for m in selected_mixes],
            text=[f"{v:+.2f}%<br>(IR: {r:+.2f})" for v, r in zip(active_cagr, ir)],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=selected_mixes, y=te, name="Tracking Error (%)", marker_color="#94a3b8",
            text=[f"{v:.2f}%" for v in te], textposition="outside",
        )
    )
    _apply_clean_layout(fig, "Active Return, Tracking Error & Information Ratio", "Portfolio Mix", "Annualized Rate (%)", height=380)
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_attribution_chart(attrib_df: pd.DataFrame, metric_col: str, title: str, yaxis_title: str) -> go.Figure:
    """Stacked relative bar chart for Asset Weights, Return Attribution, or Risk Contribution."""
    fig = go.Figure()
    mixes = attrib_df["Portfolio"].unique().tolist()
    assets = [a for a in calc.ASSET_DISPLAY_ORDER if a in attrib_df["Asset"].unique()]
    for asset in assets:
        sub = attrib_df[attrib_df["Asset"] == asset].set_index("Portfolio").reindex(mixes)
        fig.add_trace(
            go.Bar(
                x=mixes, y=sub[metric_col].values * 100.0, name=asset,
                marker_color=ASSET_COLORS.get(asset, "#64748b"),
                hovertemplate=f"<b>{asset}</b><br>%{{x}}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    _apply_clean_layout(fig, title, "Portfolio Mix", yaxis_title, height=390)
    fig.update_layout(barmode="relative")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Yearly correlation heatmap across the 5 investable asset classes."""
    fig = px.imshow(corr_df, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1.0, zmax=1.0, aspect="auto")
    _apply_clean_layout(fig, "Yearly Return Correlation Matrix (Underlying Asset Classes)", height=380, legend_horizontal=False)
    fig.update_layout(coloraxis_colorbar=dict(title="Corr"))
    return fig


def make_funding_drag_chart(drag_df: pd.DataFrame, mix_names: List[str]) -> go.Figure:
    """Dual-axis chart of explicit annual leverage funding drag & funding rate."""
    fig = go.Figure()
    for m in mix_names:
        fig.add_trace(
            go.Bar(
                x=drag_df["Year"], y=drag_df[m] * 100.0, name=f"{m} Drag",
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                hovertemplate=f"<b>{m} Drag</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=drag_df["Year"], y=drag_df["Funding Rate"] * 100.0, name="Funding Rate (+30bp)",
            mode="lines+markers", yaxis="y2", line=dict(color="#dc2626", width=2.4), marker=dict(size=6),
            hovertemplate="<b>Funding Rate</b><br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    _apply_clean_layout(fig, "Annual Leverage Funding Cost Drag & Funding Rate Trajectory", "Year", "Explicit Return Drag (%)", height=380)
    fig.update_layout(
        barmode="group", hovermode="x unified", yaxis=dict(ticksuffix="%"),
        yaxis2=dict(title="Funding Rate (%)", overlaying="y", side="right", ticksuffix="%", showgrid=False),
    )
    return fig


def make_fx_cagr_decomposition_chart(fx_out: calc.FXContributionOutput, selected_mixes: List[str]) -> go.Figure:
    """Stacked bar chart decomposing Total CAD CAGR into Local Return CAGR + FX Contribution."""
    sub = fx_out.summary_df.loc[selected_mixes]
    x_labels = [
        f"{m}<br>(USD Exp: {sub.loc[m, 'Unhedged USD Exposure']:.0%})"
        for m in selected_mixes
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=sub["Local Return CAGR"].values * 100.0,
            name="Local Return CAGR",
            marker_color="#3b82f6",
            text=[f"{v:.2%}" for v in sub["Local Return CAGR"].values],
            textposition="inside",
            hovertemplate="<b>%{x}</b><br>Local CAGR: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=sub["FX CAGR Contribution"].values * 100.0,
            name="FX Contribution (USD/CAD)",
            marker_color="#10b981",
            text=[f"{v:+.2%}" for v in sub["FX CAGR Contribution"].values],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>FX CAGR Contrib: %{y:+.2f}%<extra></extra>",
        )
    )
    _apply_clean_layout(
        fig,
        title="Annualized Return Decomposition: Local Return vs. FX Contribution (CAGR)",
        xaxis_title="Portfolio Mix (Unhedged USD Exposure)",
        yaxis_title="Annualized Return (%)",
        height=390,
    )
    fig.update_layout(barmode="relative")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_yearly_fx_contribution_chart(fx_out: calc.FXContributionOutput, selected_mixes: List[str]) -> go.Figure:
    """Yearly FX return contribution bars per mix overlaid with USD/CAD annual FX return."""
    df = fx_out.yearly_fx_df
    fig = go.Figure()
    for m in selected_mixes:
        fig.add_trace(
            go.Bar(
                x=df["Year"],
                y=df[f"{m}_FX"] * 100.0,
                name=f"{m} FX Contrib",
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                hovertemplate=f"<b>{m} FX Contrib</b><br>%{{x}}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=df["Year"],
            y=df["USDCAD_FX_Return"] * 100.0,
            name="USD/CAD Annual Return",
            mode="lines+markers",
            line=dict(color="#0f172a", width=2.2, dash="dash"),
            marker=dict(size=5),
            hovertemplate="<b>USD/CAD FX</b><br>%{x}: %{y:+.2f}%<extra></extra>",
        )
    )
    _apply_clean_layout(
        fig,
        title="Annual FX Contribution to Portfolio Returns (CAD − Local, %)",
        xaxis_title="Calendar Year",
        yaxis_title="FX Return Contribution (%)",
        height=390,
    )
    fig.update_layout(barmode="group", hovermode="x unified")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_econ_quadrant_scatter(regime_out: calc.RegimeAnalysisOutput) -> go.Figure:
    """4-Quadrant Growth (ACWI) vs. Inflation (DBC) scatter map of calendar years."""
    df = regime_out.yearly_classified_df
    econ_colors = {
        "High Growth / Low Inflation (Goldilocks)": "#059669",
        "High Growth / High Inflation (Reflation)": "#d97706",
        "Low Growth / Low Inflation (Slowdown)": "#2563eb",
        "Low Growth / High Inflation (Stagflation)": "#dc2626",
    }
    fig = go.Figure()
    for reg in calc.ECON_REGIME_ORDER:
        sub = df[df["Econ_Regime"] == reg]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Commodity"] * 100.0,
                y=sub["Public Equities"] * 100.0,
                mode="markers+text",
                name=reg.split(" (")[1].rstrip(")"),
                text=sub["Year"].str.replace(" YTD (Jan–Sep)", " YTD", regex=False),
                textposition="top center",
                textfont=dict(size=10, color=econ_colors[reg]),
                marker=dict(size=11, color=econ_colors[reg], line=dict(color="white", width=1.2)),
                customdata=np.stack(
                    [sub["Mix 1"] * 100, sub["Mix 2"] * 100, sub["Mix 3"] * 100, sub[calc.REFERENCE_COL] * 100],
                    axis=-1,
                ),
                hovertemplate=(
                    f"<b>%{{text}} — {reg}</b><br>"
                    "Growth (ACWI): %{y:+.1f}% | Inflation (DBC): %{x:+.1f}%<br>"
                    "Mix 1: %{customdata[0]:+.1f}% | Mix 2: %{customdata[1]:+.1f}%<br>"
                    "Mix 3: %{customdata[2]:+.1f}% | 70/30: %{customdata[3]:+.1f}%<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=regime_out.inflation_median * 100.0, line_dash="dash", line_color="#64748b", line_width=1.1)
    fig.add_hline(y=regime_out.growth_median * 100.0, line_dash="dash", line_color="#64748b", line_width=1.1)
    _apply_clean_layout(
        fig,
        title="4-Quadrant Economic Regime Map (Growth = ACWI vs. Inflation = DBC, Median Split)",
        xaxis_title="Inflation Proxy — Commodity Annual Return, DBC (%)",
        yaxis_title="Growth Proxy — Global Equity Annual Return, ACWI (%)",
        height=410,
    )
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_econ_regime_bar_chart(
    regime_out: calc.RegimeAnalysisOutput,
    selected_portfolios: List[str],
    active_mode: bool = False,
) -> go.Figure:
    """Grouped bar chart of Mean Annual Return or Active Return across the 4 Economic Regimes."""
    df = regime_out.econ_summary_df
    short_labels = {
        "High Growth / Low Inflation (Goldilocks)": "High Growth / Low Infl.<br>(Goldilocks)",
        "High Growth / High Inflation (Reflation)": "High Growth / High Infl.<br>(Reflation)",
        "Low Growth / Low Inflation (Slowdown)": "Low Growth / Low Infl.<br>(Slowdown)",
        "Low Growth / High Inflation (Stagflation)": "Low Growth / High Infl.<br>(Stagflation)",
    }
    metric_col = "Mean Active vs 70/30" if active_mode else "Mean Annual Return"
    ports = [p for p in selected_portfolios if not (active_mode and p == calc.REFERENCE_COL)]

    fig = go.Figure()
    for p in ports:
        sub = df[df["Portfolio"] == p].set_index("Regime").reindex(calc.ECON_REGIME_ORDER)
        vals = sub[metric_col].values * 100.0
        fig.add_trace(
            go.Bar(
                x=[short_labels[r] for r in calc.ECON_REGIME_ORDER],
                y=vals,
                name=p,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                text=[f"{v:+.1f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{p}</b><br>%{{x}}<br>{metric_col}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    title = (
        "4 Economic Regimes: Mean Active Return vs. 70/30 (%)"
        if active_mode
        else "4 Economic Regimes: Mean Annual Total Return (%)"
    )
    _apply_clean_layout(fig, title, "Economic Regime (Growth × Inflation)", f"{metric_col} (%)", height=410)
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_vol_regime_bar_chart(
    regime_out: calc.RegimeAnalysisOutput,
    selected_portfolios: List[str],
    active_mode: bool = False,
) -> go.Figure:
    """Grouped bar chart comparing portfolio performance in Low Vol vs. High Vol regimes."""
    df = regime_out.vol_summary_df
    metric_col = "Mean Active vs 70/30" if active_mode else "Mean Annual Return"
    ports = [p for p in selected_portfolios if not (active_mode and p == calc.REFERENCE_COL)]

    vol_map = (
        df.groupby("Regime")["Avg Realized Vol"]
        .first()
        .apply(lambda v: f"Avg Vol: {v:.1%}")
        .to_dict()
    )
    x_labels = [f"{r}<br>({vol_map.get(r, '')})" for r in calc.VOL_REGIME_ORDER]

    fig = go.Figure()
    for p in ports:
        sub = df[df["Portfolio"] == p].set_index("Regime").reindex(calc.VOL_REGIME_ORDER)
        vals = sub[metric_col].values * 100.0
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=vals,
                name=p,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                text=[f"{v:+.2f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{p}</b><br>%{{x}}<br>{metric_col}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    title = (
        "Volatility Regimes (Low Vol vs. High Vol): Mean Active Return vs. 70/30 (%)"
        if active_mode
        else "Volatility Regimes (Low Vol vs. High Vol): Mean Annual Total Return (%)"
    )
    _apply_clean_layout(fig, title, "Within-Year Realized Volatility Regime", f"{metric_col} (%)", height=390)
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


# ---------------------------------------------------------------------------
# Plotly Chart Builders — Page 2 (Decision Tree Return-Bucket Forecast)
# ---------------------------------------------------------------------------
def make_horizon_bucket_probabilities_chart(suite: calc.DecisionTreeSuiteResult) -> go.Figure:
    """Grouped bar chart comparing predicted bucket probabilities (-6%..+6%) across 1M, 3M, 6M."""
    fig = go.Figure()
    x_labels = [calc.BUCKET_SHORT_LABELS[b] for b in calc.RETURN_BUCKETS]

    for h in calc.PREDICTION_HORIZONS:
        res = suite.results_by_horizon[h]
        probs = [res.latest_class_probs.get(b, 0.0) * 100.0 for b in calc.RETURN_BUCKETS]
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=probs,
                name=f"{h}-Month Forward (Pred: {calc.BUCKET_SHORT_LABELS[res.latest_pred_bucket]})",
                marker_color=HORIZON_COLORS.get(h, "#334155"),
                text=[f"{p:.0f}%" if p >= 5 else "" for p in probs],
                textposition="outside",
                hovertemplate=f"<b>{h}-Month Forecast</b><br>Bucket %{{x}}: %{{y:.1f}}%<extra></extra>",
            )
        )

    _apply_clean_layout(
        fig,
        title=f"Forecasted Return-Bucket Probabilities as of {suite.results_by_horizon[1].latest_asof_date.strftime('%Y-%m-%d')}",
        xaxis_title="Forward Return Bucket",
        yaxis_title="Predicted Probability (%)",
        height=390,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%", range=[0, 108])
    return fig


def make_horizon_accuracy_comparison_chart(suite: calc.DecisionTreeSuiteResult) -> go.Figure:
    """Grouped bar chart of OOS evaluation metrics across 1M, 3M, and 6M horizons."""
    df = suite.horizon_summary_df
    metrics = [
        ("OOS Exact Accuracy", "Exact 5-Bucket Acc", "#2563eb"),
        ("OOS Within ±1 Bucket", "Within ±1 Bucket Acc", "#059669"),
        ("OOS Directional Hit Rate", "Directional Hit Rate", "#7c3aed"),
        ("OOS Balanced Accuracy", "Balanced Accuracy", "#d97706"),
    ]
    fig = go.Figure()
    for col, label, color in metrics:
        vals = df[col].values * 100.0
        fig.add_trace(
            go.Bar(
                x=df["Horizon"],
                y=vals,
                name=label,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{label}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.add_hline(
        y=20.0,
        line_dash="dot",
        line_color="#94a3b8",
        annotation_text="Random 5-Bucket Baseline (20%)",
        annotation_position="bottom right",
    )
    _apply_clean_layout(
        fig,
        title="Out-of-Sample Model Evaluation Across Forecast Horizons",
        xaxis_title="Forecast Horizon",
        yaxis_title="Accuracy / Hit Rate (%)",
        height=390,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%", range=[0, 112])
    return fig


def make_decision_tree_diagram(res: calc.DecisionTreeHorizonResult) -> go.Figure:
    """Interactive Plotly visualization of the fitted Decision Tree with highlighted live forecast path."""
    nodes = res.tree_nodes_df
    node_lookup = nodes.set_index("node_id")

    fig = go.Figure()

    std_ex, std_ey = [], []
    act_ex, act_ey = [], []
    edge_mid_x, edge_mid_y, edge_labels = [], [], []

    for _, row in nodes.iterrows():
        pid = row["parent_id"]
        if pd.isna(pid):
            continue
        p_row = node_lookup.loc[int(pid)]
        x0, y0 = float(p_row["x"]), float(p_row["y"])
        x1, y1 = float(row["x"]), float(row["y"])
        is_act_edge = bool(row["is_active"]) and bool(p_row["is_active"])

        if is_act_edge:
            act_ex.extend([x0, x1, None])
            act_ey.extend([y0, y1, None])
        else:
            std_ex.extend([x0, x1, None])
            std_ey.extend([y0, y1, None])

        edge_mid_x.append(0.5 * (x0 + x1))
        edge_mid_y.append(0.5 * (y0 + y1) + 0.08)
        edge_labels.append(str(row["branch"]))

    if std_ex:
        fig.add_trace(
            go.Scatter(
                x=std_ex,
                y=std_ey,
                mode="lines",
                line=dict(color="#cbd5e1", width=1.6),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    if act_ex:
        fig.add_trace(
            go.Scatter(
                x=act_ex,
                y=act_ey,
                mode="lines",
                name="Active Forecast Path",
                line=dict(color="#f59e0b", width=3.8),
                hoverinfo="skip",
                showlegend=True,
            )
        )

    if edge_mid_x:
        fig.add_trace(
            go.Scatter(
                x=edge_mid_x,
                y=edge_mid_y,
                mode="text",
                text=edge_labels,
                textfont=dict(size=11, color="#475569"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for bucket in calc.RETURN_BUCKETS:
        sub = nodes[nodes["dom_bucket"] == bucket]
        if sub.empty:
            continue
        line_colors = ["#f59e0b" if a else "#ffffff" for a in sub["is_active"]]
        line_widths = [3.2 if a else 1.5 for a in sub["is_active"]]
        symbols = ["square" if leaf else "circle" for leaf in sub["is_leaf"]]
        sizes = [26 if leaf else 22 for leaf in sub["is_leaf"]]

        hover_texts = [
            (
                f"<b>Node #{int(r['node_id'])} ({'Leaf' if r['is_leaf'] else 'Split'})</b><br>"
                f"{r['rule_text']}<br>"
                f"Samples: {int(r['n_samples'])} | Gini: {r['impurity']:.3f}<br>"
                f"Dominant Bucket: <b>{calc.BUCKET_SHORT_LABELS[int(r['dom_bucket'])]}</b> ({r['dom_conf']:.1%})<br>"
                f"Prob-Wt Expected Return: {r['expected_return_pct']:+.2f}%<br>"
                f"Probs: {r['prob_summary']}"
                + ("<br><b>★ Active Forecast Path</b>" if r["is_active"] else "")
            )
            for _, r in sub.iterrows()
        ]

        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["y"],
                mode="markers",
                name=f"Dom: {calc.BUCKET_SHORT_LABELS[bucket]}",
                marker=dict(
                    symbol=symbols,
                    size=sizes,
                    color=BUCKET_COLORS[bucket],
                    line=dict(color=line_colors, width=line_widths),
                ),
                text=hover_texts,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    n_leaves = int(nodes["is_leaf"].sum())
    font_sz = 9 if n_leaves <= 10 else 8
    for _, r in nodes.iterrows():
        fig.add_annotation(
            x=float(r["x"]),
            y=float(r["y"]),
            text=str(r["node_label"]),
            showarrow=False,
            yshift=26 if not r["is_leaf"] else -26,
            font=dict(size=font_sz, color="#0f172a"),
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#f59e0b" if r["is_active"] else "#e2e8f0",
            borderwidth=1.4 if r["is_active"] else 0.8,
            borderpad=3,
        )

    max_depth = int(nodes["depth"].max()) if not nodes.empty else 1
    _apply_clean_layout(
        fig,
        title=(
            f"Decision Tree Structure — {res.target_name} ({res.horizon_months}-Month Return Buckets) "
            f"| Gold = Active Path as of {res.latest_asof_date.strftime('%Y-%m-%d')}"
        ),
        height=max(460, 125 * (max_depth + 1)),
    )
    fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(
        visible=False,
        showgrid=False,
        zeroline=False,
        range=[-max_depth - 0.75, 0.75],
    )
    return fig


def make_feature_importance_chart(res: calc.DecisionTreeHorizonResult, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top Decision Tree factor importances colored by factor group."""
    fi = res.feature_importance_df
    fi_nonzero = fi[fi["Importance"] > 0].head(top_n)
    if fi_nonzero.empty:
        fi_nonzero = fi.head(top_n)
    fi_plot = fi_nonzero.iloc[::-1]

    fig = go.Figure()
    for grp in calc.FACTOR_GROUPS.keys():
        sub = fi_plot[fi_plot["Factor_Group"] == grp]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                y=sub["Feature"],
                x=sub["Importance"] * 100.0,
                orientation="h",
                name=grp,
                marker_color=FACTOR_GROUP_COLORS.get(grp, "#64748b"),
                text=[f"{v:.1f}%" for v in sub["Importance"] * 100.0],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
            )
        )

    _apply_clean_layout(
        fig,
        title=f"Top Driving Factors ({res.horizon_months}-Month Horizon)",
        xaxis_title="Gini Feature Importance (%)",
        yaxis_title="",
        height=390,
    )
    fig.update_layout(barmode="stack")
    max_val = float(fi_plot["Importance"].max() * 100.0) if not fi_plot.empty else 50.0
    fig.update_xaxes(ticksuffix="%", range=[0, max(20.0, max_val * 1.25)])
    return fig


def make_factor_group_share_chart(res: calc.DecisionTreeHorizonResult) -> go.Figure:
    """Bar chart summarizing total importance share by factor group (FX, Momentum, Vol/Macro)."""
    gdf = res.group_importance_df
    fig = go.Figure(
        go.Bar(
            x=gdf["Factor_Group"],
            y=gdf["Importance"] * 100.0,
            marker_color=[FACTOR_GROUP_COLORS.get(g, "#64748b") for g in gdf["Factor_Group"]],
            text=[f"{v:.1f}%" for v in gdf["Importance"] * 100.0],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Total Importance Share: %{y:.1f}%<extra></extra>",
        )
    )
    _apply_clean_layout(
        fig,
        title=f"Importance Share by Factor Family ({res.horizon_months}-Month)",
        xaxis_title="Factor Category",
        yaxis_title="Share of Tree Splits (%)",
        height=390,
        legend_horizontal=False,
    )
    fig.update_yaxes(ticksuffix="%", range=[0, 110])
    return fig


def make_bucket_predictions_timeline_chart(res: calc.DecisionTreeHorizonResult) -> go.Figure:
    """Timeline comparing Actual Continuous Return, Actual Bucket, and Predicted Bucket (Train vs OOS Test)."""
    df = res.predictions_df
    fig = go.Figure()

    fig.add_vrect(
        x0=res.test_start,
        x1=res.test_end,
        fillcolor="rgba(37, 99, 235, 0.07)",
        line_width=0,
        annotation_text="Out-of-Sample Test Period",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#1d4ed8"),
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Actual_Return"] * 100.0,
            mode="lines",
            name=f"Actual Forward {res.horizon_months}M Return (%)",
            line=dict(color="#94a3b8", width=1.6),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Actual Return: %{y:+.2f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Actual_Bucket"],
            mode="markers",
            name="Actual Bucket",
            marker=dict(
                size=7,
                color=[BUCKET_COLORS[int(b)] for b in df["Actual_Bucket"]],
                opacity=0.85,
                line=dict(color="white", width=0.8),
            ),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Actual Bucket: %{y:+.0f}%<extra></extra>",
        )
    )

    test_sub = df[df["Split"] == "Test (OOS)"]
    train_sub = df[df["Split"] == "Train"]

    fig.add_trace(
        go.Scatter(
            x=train_sub["Date"],
            y=train_sub["Pred_Bucket"],
            mode="lines",
            name="Predicted Bucket (Train)",
            line=dict(color="#0f172a", width=1.4, dash="dot"),
            hovertemplate="<b>%{x|%Y-%m-%d} (Train)</b><br>Predicted Bucket: %{y:+.0f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_sub["Date"],
            y=test_sub["Pred_Bucket"],
            mode="lines+markers",
            name="Predicted Bucket (OOS Test)",
            line=dict(color="#2563eb", width=2.4),
            marker=dict(size=6, symbol="diamond", color="#2563eb"),
            hovertemplate="<b>%{x|%Y-%m-%d} (OOS Test)</b><br>Predicted Bucket: %{y:+.0f}%<extra></extra>",
        )
    )

    for lvl in calc.RETURN_BUCKETS:
        fig.add_hline(y=lvl, line_dash="dot", line_color="#e2e8f0", line_width=0.9)

    _apply_clean_layout(
        fig,
        title=f"Actual vs. Predicted Return Buckets Over Time ({res.horizon_months}-Month Forward Return)",
        xaxis_title="Observation Date (Feature As-Of Date)",
        yaxis_title="Forward Return / Bucket (%)",
        height=410,
    )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(ticksuffix="%", tickvals=[-12, -9, -6, -3, 0, 3, 6, 9, 12])
    return fig


def make_confusion_matrix_heatmap(res: calc.DecisionTreeHorizonResult) -> go.Figure:
    """5×5 Confusion Matrix heatmap for Out-of-Sample Test return buckets."""
    cm_df = res.confusion_df
    fig = px.imshow(
        cm_df,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        labels=dict(x="Predicted Bucket", y="Actual Bucket", color="Count"),
    )
    _apply_clean_layout(
        fig,
        title=f"Out-of-Sample Confusion Matrix ({res.horizon_months}-Month, n={res.n_test})",
        xaxis_title="Predicted Return Bucket",
        yaxis_title="Actual Return Bucket",
        height=390,
        legend_horizontal=False,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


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


# ---------------------------------------------------------------------------
# Page 1 Renderer — Historical Performance, Risk, FX & Regimes (Yearly CAD)
# ---------------------------------------------------------------------------
def render_page_1(case_source, etf_source) -> None:
    with st.sidebar:
        st.subheader("Page 1 Controls")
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

    st.title("📊 Page 1 — Historical Performance, Risk, FX & Regimes (Yearly CAD)")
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


# ---------------------------------------------------------------------------
# Page 2 Renderer — Decision Tree Return-Bucket Forecast (1M, 3M & 6M)
# ---------------------------------------------------------------------------
def render_page_2(case_source, etf_source) -> None:
    monthly_ds = calc.load_monthly_factor_dataset(
        case_study_source=case_source,
        etf_returns_source=etf_source,
    )

    min_dt = monthly_ds.min_date.date()
    max_dt = monthly_ds.max_date.date()
    default_start = dt.date(2010, 1, 31) if min_dt <= dt.date(2010, 1, 31) <= max_dt else min_dt
    default_end = max_dt

    st.title("🌳 Page 2 — Decision Tree Return-Bucket Forecast (1M / 3M / 6M)")
    st.caption(
        "CART Decision Tree predicting discrete forward CAD return buckets "
        "**(-6%, -3%, 0%, +3%, +6%)** using **FX**, **Momentum**, and **Volatility / Drawdown / Macro** factors "
        "with strict point-in-time anti-leakage windowing."
    )

    # Top Lookback Period & Target Control Strip
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.0, 1.0])
    with ctrl_col1:
        target_name = st.selectbox(
            "Target Portfolio / Asset Class",
            options=monthly_ds.target_options,
            index=0,
            help="Select any Asset Mix, the 70/30 Monthly Proxy, or an individual underlying asset class.",
        )
    with ctrl_col2:
        lookback_start = st.date_input(
            "Lookback Start Date",
            value=default_start,
            min_value=min_dt,
            max_value=max_dt,
            help="Earliest monthly observation included in Decision Tree training/evaluation (12M trailing features require 2009 history).",
        )
    with ctrl_col3:
        lookback_end = st.date_input(
            "Lookback End Date",
            value=default_end,
            min_value=min_dt,
            max_value=max_dt,
            help="Latest date used for training and as-of date for 1M, 3M, and 6M forward forecasts. Pick an earlier date to inspect post-lookback realized returns.",
        )

    with st.sidebar:
        st.subheader("Page 2 Model Controls")
        selected_groups = st.multiselect(
            "Factor Families",
            options=list(calc.FACTOR_GROUPS.keys()),
            default=list(calc.FACTOR_GROUPS.keys()),
        )
        max_depth = st.slider(
            "Max Tree Depth",
            min_value=2,
            max_value=7,
            value=4,
            help="Controls tree complexity and interpretability.",
        )
        min_samples_leaf = st.slider(
            "Min Samples per Leaf",
            min_value=2,
            max_value=20,
            value=6,
            help="Higher values prevent overfitting on small return-bucket regimes.",
        )
        train_pct = st.slider(
            "Chronological Train Split (%)",
            min_value=60,
            max_value=85,
            value=75,
            step=5,
            help="Chronological split with multi-month target purging between Train and Test.",
        )
        cw_choice = st.radio(
            "Class Weighting",
            options=["Uniform (Empirical Prior)", "Balanced (Tail-Sensitive)"],
            index=0,
            help="Uniform preserves empirical return drift; Balanced upweights rare -6% / +6% tail buckets.",
        )
        class_weight = "balanced" if "Balanced" in cw_choice else None

        with st.expander("Bucket Threshold Definitions", expanded=False):
            for b in calc.RETURN_BUCKETS:
                st.markdown(f"- **{calc.BUCKET_RANGE_LABELS[b]}**")

    if not selected_groups:
        st.warning("Select at least one Factor Family in the sidebar.")
        st.stop()

    if lookback_start >= lookback_end:
        st.error("Lookback Start Date must be strictly earlier than Lookback End Date.")
        st.stop()

    try:
        suite = calc.run_decision_tree_suite(
            monthly_dataset=monthly_ds,
            target_name=target_name,
            lookback_start=pd.Timestamp(lookback_start),
            lookback_end=pd.Timestamp(lookback_end),
            selected_groups=selected_groups,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            train_ratio=train_pct / 100.0,
            class_weight=class_weight,
        )
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()

    # 1. Executive Forecast Strip (1M, 3M, 6M Side-by-Side Cards)
    st.subheader(
        f"Forward Return-Bucket Forecasts — {target_name} "
        f"(As of {suite.results_by_horizon[1].latest_asof_date.strftime('%Y-%m-%d')})"
    )
    f_cols = st.columns(3)
    for col, h in zip(f_cols, calc.PREDICTION_HORIZONS):
        res = suite.results_by_horizon[h]
        pred_lbl = calc.BUCKET_SHORT_LABELS[res.latest_pred_bucket]
        with col:
            st.metric(
                label=f"{h}-Month Forward Forecast",
                value=f"{pred_lbl} Bucket",
                delta=f"Prob-Wt Exp: {res.latest_expected_return_pct:+.2f}% ({res.latest_confidence:.0%} conf)",
                delta_color="normal" if res.latest_expected_return_pct >= 0 else "inverse",
            )
            realized_note = (
                f"Realized Post-Lookback: **{res.post_lookback_actual_return:+.2%} "
                f"({calc.BUCKET_SHORT_LABELS[res.post_lookback_actual_bucket]})**"
                if res.post_lookback_actual_return is not None and res.post_lookback_actual_bucket is not None
                else "Status: **Live Forward Forecast (Pending)**"
            )
            st.caption(
                f"OOS Exact Acc: **{res.test_accuracy:.1%}** | Within ±1 Bucket: **{res.test_within_one_bucket_acc:.1%}** | "
                f"Dir Hit: **{res.test_directional_acc:.1%}**\n\n{realized_note}"
            )

    st.divider()

    # 2. Multi-Horizon Probability & OOS Accuracy Overview
    ov1, ov2 = st.columns(2)
    with ov1:
        st.plotly_chart(make_horizon_bucket_probabilities_chart(suite), use_container_width=True)
    with ov2:
        st.plotly_chart(make_horizon_accuracy_comparison_chart(suite), use_container_width=True)

    st.subheader("Multi-Horizon Forecast & Validation Summary (1M vs. 3M vs. 6M)")
    st.dataframe(format_horizon_summary_table(suite), use_container_width=True)

    st.divider()

    # 3. Per-Horizon Deep-Dive Tabs (1-Month, 3-Month, 6-Month)
    st.subheader("Horizon Deep-Dive: Decision Tree Rules, Factor Drivers & Out-of-Sample Diagnostics")
    tabs = st.tabs(["1-Month Forecast", "3-Month Forecast", "6-Month Forecast"])

    for tab, h in zip(tabs, calc.PREDICTION_HORIZONS):
        res = suite.results_by_horizon[h]
        with tab:
            st.caption(
                f"Settled Lookback Window: **{res.effective_start.strftime('%Y-%m-%d')} → {res.effective_end.strftime('%Y-%m-%d')}** | "
                f"Train: **{res.n_train} mos** ({res.train_start.strftime('%Y-%m')} to {res.train_end.strftime('%Y-%m')}) | "
                f"Purged Gap: **{res.n_purged} mos** | "
                f"OOS Test: **{res.n_test} mos** ({res.test_start.strftime('%Y-%m')} to {res.test_end.strftime('%Y-%m')}) | "
                f"Train Acc: **{res.train_accuracy:.1%}** vs. OOS Test Acc: **{res.test_accuracy:.1%}**"
            )

            # Interactive Decision Tree Diagram
            st.plotly_chart(make_decision_tree_diagram(res), use_container_width=True)

            # Active Forecast Decision Path Box
            with st.container(border=True):
                st.markdown(
                    f"**Active Forecast Decision Path as of {res.latest_asof_date.strftime('%Y-%m-%d')} "
                    f"({h}-Month Horizon → Predicted Bucket: {calc.BUCKET_SHORT_LABELS[res.latest_pred_bucket]})**"
                )
                for step in res.latest_decision_path:
                    st.markdown(f"- {step}")

            # Feature Importance & Factor Family Breakdown
            fi1, fi2 = st.columns([1.35, 1.0])
            with fi1:
                st.plotly_chart(make_feature_importance_chart(res), use_container_width=True)
            with fi2:
                st.plotly_chart(make_factor_group_share_chart(res), use_container_width=True)

            # Timeline & Confusion Matrix
            tm1, tm2 = st.columns([1.4, 1.0])
            with tm1:
                st.plotly_chart(make_bucket_predictions_timeline_chart(res), use_container_width=True)
            with tm2:
                st.plotly_chart(make_confusion_matrix_heatmap(res), use_container_width=True)

            # Expanders for Factor Snapshot, Full Text Tree Rules & Prediction Log
            ex1, ex2 = st.columns(2)
            with ex1:
                with st.expander(f"Current Factor Values as of {res.latest_asof_date.strftime('%Y-%m-%d')}", expanded=False):
                    snap_rows = []
                    for f_code in res.feature_names:
                        val = res.latest_feature_values[f_code]
                        fmt_val = f"{val:+.2f}" if f_code in calc.NON_PCT_FEATURES else f"{val:+.2%}"
                        snap_rows.append(
                            {
                                "Factor": calc.FEATURE_DISPLAY_NAMES.get(f_code, f_code),
                                "Family": calc.FEATURE_TO_GROUP.get(f_code, "Other"),
                                "Value": fmt_val,
                            }
                        )
                    st.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)

            with ex2:
                with st.expander(f"Complete Text Decision Rules ({h}-Month Tree)", expanded=False):
                    st.code(res.tree_rules_text, language="text")

            with st.expander(f"Historical Predictions & Bucket Probabilities ({h}-Month)", expanded=False):
                pred_disp = res.predictions_df.copy()
                pred_disp["Date"] = pred_disp["Date"].dt.strftime("%Y-%m-%d")
                pred_disp["Target_End_Date"] = pred_disp["Target_End_Date"].dt.strftime("%Y-%m-%d")
                st.dataframe(
                    pred_disp.style.format(
                        {
                            "Actual_Return": "{:+.2%}",
                            "Expected_Bucket_Return_Pct": "{:+.2f}%",
                            "Prob_-6": "{:.1%}",
                            "Prob_-3": "{:.1%}",
                            "Prob_0": "{:.1%}",
                            "Prob_3": "{:.1%}",
                            "Prob_6": "{:.1%}",
                        }
                    ),
                    use_container_width=True,
                )

            st.download_button(
                f"Download {h}-Month Predictions (CSV)",
                data=res.predictions_df.to_csv(index=False).encode("utf-8"),
                file_name=f"decision_tree_{target_name.lower().replace(' ', '_')}_{h}m_predictions.csv",
                mime="text/csv",
                key=f"dl_dt_{h}m",
            )


# ---------------------------------------------------------------------------
# Main Multi-Page Application Router
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Asset Mix Lab — Historical & Decision Tree Forecast",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.title("📊 Asset Mix Lab")
        page = st.radio(
            "Analysis Page",
            options=[
                "Page 1: Historical Performance, Risk, FX & Regimes",
                "Page 2: Decision Tree Return-Bucket Forecast (1M / 3M / 6M)",
            ],
            index=1,
        )
        st.divider()

        with st.expander("Upload Custom Excel Files (Optional)", expanded=False):
            uploaded_case = st.file_uploader("Case Study.xlsx", type=["xlsx"])
            uploaded_etf = st.file_uploader("etf_monthly_and_yearly_total_returns.xlsx", type=["xlsx"])

    case_source = uploaded_case if uploaded_case is not None else Path("Case Study.xlsx")
    etf_source = uploaded_etf if uploaded_etf is not None else Path("etf_monthly_and_yearly_total_returns.xlsx")

    if isinstance(case_source, Path) and not case_source.exists():
        st.error("`Case Study.xlsx` not found. Upload it in the sidebar.")
        st.stop()
    if isinstance(etf_source, Path) and not etf_source.exists():
        st.error("`etf_monthly_and_yearly_total_returns.xlsx` not found. Upload it in the sidebar.")
        st.stop()

    if page.startswith("Page 1"):
        render_page_1(case_source, etf_source)
    else:
        render_page_2(case_source, etf_source)


if __name__ == "__main__":
    main()
