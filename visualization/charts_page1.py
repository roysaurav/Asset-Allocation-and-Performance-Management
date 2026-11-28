"""Plotly chart builders for Page 1 (Historical Performance, Risk, FX & Regimes)."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import calculations as calc
from .theme import ASSET_COLORS, PORTFOLIO_COLORS, _apply_clean_layout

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
