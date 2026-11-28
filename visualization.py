"""3-Page Interactive Streamlit Dashboard (Page 1: Yearly CAD | Pages 2 & 3: Monthly CAD).

Strictly 3 pages:
    Page 1 — Historical Performance, Risk & Mix Profiles vs. 70/30 Reference (YEARLY DATA)
    Page 2 — Future Potential Gain/Loss Range Simulator (MONTHLY DATA)
    Page 3 — ML Pattern & Signal Detection: GMM, Isolation Forest, RF & PCA (MONTHLY DATA)

Run locally:
    streamlit run visualization.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import calculations as calc


# ---------------------------------------------------------------------------
# Color Palette & Layout Helpers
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

REGIME_COLORS: Dict[str, str] = {
    "Low-Rate / Bond-Diversified": "#2563eb",
    "Reflationary / Low-Vol Boom": "#10b981",
    "Higher-Rate / Positive Corr": "#dc2626",
}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _apply_clean_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 420,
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
# PAGE 1 CHARTS (YEARLY DATA): Historical Performance, Risk & Mix Profiles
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




def make_econ_quadrant_scatter(regime_out: calc.Page1RegimeOutput) -> go.Figure:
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
    regime_out: calc.Page1RegimeOutput,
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
    regime_out: calc.Page1RegimeOutput,
    selected_portfolios: List[str],
    active_mode: bool = False,
) -> go.Figure:
    """Grouped bar chart comparing portfolio performance in Low Vol vs. High Vol regimes."""
    df = regime_out.vol_summary_df
    metric_col = "Mean Active vs 70/30" if active_mode else "Mean Annual Return"
    ports = [p for p in selected_portfolios if not (active_mode and p == calc.REFERENCE_COL)]

    # Annotate x-labels with average realized volatility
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




def make_fx_cagr_decomposition_chart(fx_out: calc.Page1FXOutput, selected_mixes: List[str]) -> go.Figure:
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


def make_yearly_fx_contribution_chart(fx_out: calc.Page1FXOutput, selected_mixes: List[str]) -> go.Figure:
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


# ---------------------------------------------------------------------------
# PAGE 2 CHARTS (MONTHLY DATA): Future Potential Gain/Loss Range Simulator
# ---------------------------------------------------------------------------
def make_monthly_gain_loss_range_chart(
    sim: calc.MonthlySimulationOutput,
    selected_portfolios: List[str],
    active_mode: bool = False,
) -> go.Figure:
    """Horizontal range chart (P5 Bear → Median → P95 Bull) from monthly-step simulations."""
    fig = go.Figure()
    df = sim.summary_df.loc[selected_portfolios]

    for p in reversed(selected_portfolios):
        row = df.loc[p]
        color = PORTFOLIO_COLORS.get(p, "#334155")
        short_lbl = "70/30 Ref (Mo.)" if p == calc.REFERENCE_PROXY_COL else p
        if active_mode:
            if p == calc.REFERENCE_PROXY_COL:
                continue
            p5, med, p95 = row["Active P5"] * 100, row["Active Median"] * 100, row["Active P95"] * 100
            prob_txt = f"Beat 70/30: {row['Prob Beat 70/30']:.1%}"
        else:
            p5, med, p95 = row["P5 (Bear)"] * 100, row["P50 (Median)"] * 100, row["P95 (Bull)"] * 100
            prob_txt = f"Prob > 0%: {row['Prob > 0%']:.1%} | P5 MaxDD: {row['P5 MaxDD (Stress)']:.1%}"

        fig.add_trace(
            go.Scatter(
                x=[p5, p95], y=[short_lbl, short_lbl], mode="lines",
                line=dict(color=_hex_to_rgba(color, 0.35), width=14),
                showlegend=False, hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p5, med, p95], y=[short_lbl, short_lbl, short_lbl], mode="markers+text",
                name=short_lbl, showlegend=False,
                marker=dict(
                    size=[11, 15, 11],
                    symbol=["triangle-left", "diamond", "triangle-right"],
                    color=["#dc2626", color, "#059669"],
                    line=dict(color="white", width=1.2),
                ),
                text=[f"{p5:+.1f}%", f"{med:+.1f}%", f"{p95:+.1f}%"],
                textposition=["bottom center", "top center", "bottom center"],
                textfont=dict(size=10, color="#1e293b"),
                hovertemplate=f"<b>{short_lbl}</b> ({prob_txt})<br>Value: %{{x:+.2f}}%<extra></extra>",
            )
        )

    fig.add_vline(x=0, line_dash="dash", line_color="#64748b", line_width=1.2)
    title = (
        f"{sim.horizon_years}-Year ({sim.horizon_months}M) Active Spread Range vs. 70/30 (P5 → Median → P95)"
        if active_mode
        else f"{sim.horizon_years}-Year ({sim.horizon_months}M) Cumulative Total Return Range (P5 → Median → P95)"
    )
    _apply_clean_layout(
        fig,
        title=title,
        xaxis_title="Active Cumulative Spread vs. 70/30 (%)" if active_mode else "Cumulative Total Return (%)",
        yaxis_title="",
        height=390,
    )
    fig.update_xaxes(ticksuffix="%")
    return fig


def make_monthly_wealth_fan_chart(sim: calc.MonthlySimulationOutput, focus_mix: str) -> go.Figure:
    """Month-by-month $100 projected wealth fan cone comparing focus mix vs. 70/30 proxy."""
    fig = go.Figure()
    mix_fan = sim.fan_df[sim.fan_df["Portfolio"] == focus_mix]
    ref_fan = sim.fan_df[sim.fan_df["Portfolio"] == calc.REFERENCE_PROXY_COL]
    color = PORTFOLIO_COLORS.get(focus_mix, "#2563eb")
    mos = mix_fan["Month"].values

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([mos, mos[::-1]]),
            y=np.concatenate([mix_fan["P95"].values, mix_fan["P5"].values[::-1]]),
            fill="toself", fillcolor=_hex_to_rgba(color, 0.14),
            line=dict(color="rgba(255,255,255,0)"), name=f"{focus_mix} P5–P95", hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([mos, mos[::-1]]),
            y=np.concatenate([mix_fan["P75"].values, mix_fan["P25"].values[::-1]]),
            fill="toself", fillcolor=_hex_to_rgba(color, 0.28),
            line=dict(color="rgba(255,255,255,0)"), name=f"{focus_mix} P25–P75", hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mos, y=mix_fan["P50"], mode="lines", name=f"{focus_mix} Median",
            line=dict(color=color, width=3),
            hovertemplate=f"<b>{focus_mix} Median</b><br>Month %{{x}}: $%{{y:.1f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mos, y=ref_fan["P50"], mode="lines", name="70/30 Monthly Proxy Median",
            line=dict(color="#0f172a", width=2.4, dash="dash"),
            hovertemplate="<b>70/30 Median</b><br>Month %{x}: $%{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mos, y=ref_fan["P5"], mode="lines", name="70/30 P5 Bear",
            line=dict(color="#64748b", width=1.6, dash="dot"),
            hovertemplate="<b>70/30 P5</b><br>Month %{x}: $%{y:.1f}<extra></extra>",
        )
    )
    _apply_clean_layout(
        fig,
        title=f"Monthly Projected Wealth Cone ($100 Start, 0–{sim.horizon_months} Months): {focus_mix} vs. 70/30",
        xaxis_title="Forecast Horizon (Months)",
        yaxis_title="Projected Wealth (CAD)",
        height=410,
    )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickprefix="$")
    return fig


def make_monthly_active_distribution_chart(sim: calc.MonthlySimulationOutput, mix_names: List[str]) -> go.Figure:
    """Violin plot of terminal active returns vs. 70/30 across monthly-step paths."""
    fig = go.Figure()
    for m in mix_names:
        fig.add_trace(
            go.Violin(
                y=sim.terminal_active[m] * 100.0, name=m,
                box_visible=True, meanline_visible=True,
                fillcolor=_hex_to_rgba(PORTFOLIO_COLORS.get(m, "#334155"), 0.35),
                line_color=PORTFOLIO_COLORS.get(m, "#334155"), points=False,
            )
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#0f172a", annotation_text="70/30 Breakeven (0%)")
    _apply_clean_layout(
        fig,
        title=f"{sim.horizon_years}-Year Active Spread Distribution ({sim.n_sims:,} Monthly Paths)",
        xaxis_title="Portfolio Mix",
        yaxis_title="Cumulative Active Gain / Loss (%)",
        height=410,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_monthly_maxdd_distribution_chart(
    sim: calc.MonthlySimulationOutput,
    selected_portfolios: List[str],
) -> go.Figure:
    """Violin plot comparing simulated intra-horizon monthly Maximum Drawdowns."""
    fig = go.Figure()
    for p in selected_portfolios:
        short_lbl = "70/30 Ref (Mo.)" if p == calc.REFERENCE_PROXY_COL else p
        color = PORTFOLIO_COLORS.get(p, "#334155")
        fig.add_trace(
            go.Violin(
                y=sim.max_drawdowns[p] * 100.0, name=short_lbl,
                box_visible=True, meanline_visible=True,
                fillcolor=_hex_to_rgba(color, 0.32),
                line_color=color, points=False,
            )
        )
    _apply_clean_layout(
        fig,
        title=f"Simulated Intra-Horizon Monthly Max Drawdown ({sim.horizon_years}Y / {sim.horizon_months}M)",
        xaxis_title="Portfolio",
        yaxis_title="Peak-to-Trough Max Drawdown (%)",
        height=400,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_monthly_funding_sensitivity_chart(
    sens_df: pd.DataFrame,
    mix_names: List[str],
    horizon_years: int,
) -> go.Figure:
    """Funding rate stress curve showing Probability of Beating 70/30 across 0.5%–6% CAD funding."""
    fig = go.Figure()
    for m in mix_names:
        sub = sens_df[sens_df["Portfolio"] == m]
        fig.add_trace(
            go.Scatter(
                x=sub["Funding Rate"] * 100.0,
                y=sub["Prob Beat 70/30"] * 100.0,
                mode="lines+markers", name=m,
                line=dict(color=PORTFOLIO_COLORS.get(m, "#334155"), width=2.8),
                marker=dict(size=7),
                customdata=np.stack([sub["Active Median"].values * 100.0, sub["P5 MaxDD (Stress)"].values * 100.0], axis=-1),
                hovertemplate=(
                    f"<b>{m}</b><br>Funding Rate: %{{x:.2f}}%<br>"
                    "Prob Beat 70/30: %{y:.1f}%<br>"
                    "Median Active: %{customdata[0]:+.2f}% | P5 MaxDD: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
    fig.add_hline(y=50, line_dash="dash", line_color="#64748b", annotation_text="50% Coin-Flip")
    _apply_clean_layout(
        fig,
        title=f"Funding Rate Stress Test ({horizon_years}Y Monthly Sim): Prob. of Beating 70/30",
        xaxis_title="Assumed Annual CAD Funding Rate (%)",
        yaxis_title="Probability of Beating 70/30 (%)",
        height=400,
    )
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    return fig


# ---------------------------------------------------------------------------
# PAGE 3 CHARTS (MONTHLY DATA): Machine Learning Pattern & Signal Detection
# ---------------------------------------------------------------------------
def make_monthly_regime_timeline_chart(regime_out: calc.MLRegimeOutput) -> go.Figure:
    """Stacked area chart of monthly GMM posterior macro regime probabilities."""
    df = regime_out.timeline_df
    fig = go.Figure()
    for lbl in calc.REGIME_ORDER:
        col = f"Prob_{lbl}"
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["Date"], y=df[col] * 100.0, mode="lines", stackgroup="one", name=lbl,
                    line=dict(width=0.6, color=REGIME_COLORS[lbl]),
                    fillcolor=_hex_to_rgba(REGIME_COLORS[lbl], 0.74),
                    hovertemplate=f"<b>{lbl}</b><br>%{{x|%Y-%m}}: %{{y:.1f}}%<extra></extra>",
                )
            )
    _apply_clean_layout(
        fig,
        title="Monthly ML Macro Regime Detection (GMM Posterior Probabilities)",
        xaxis_title="Month",
        yaxis_title="Regime Probability (%)",
        height=400,
    )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    return fig


def make_monthly_regime_conditional_chart(regime_out: calc.MLRegimeOutput, mix_names: List[str]) -> go.Figure:
    """Grouped bar chart of annualized active return vs. 70/30 inside each GMM macro regime."""
    perf = regime_out.conditional_perf_df
    fig = go.Figure()
    for m in mix_names:
        sub = perf[perf["Portfolio"] == m].set_index("Regime").reindex(calc.REGIME_ORDER)
        vals = sub["Ann. Active vs 70/30"].values * 100.0
        fig.add_trace(
            go.Bar(
                x=calc.REGIME_ORDER, y=vals, name=m,
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                text=[f"{v:+.2f}%" for v in vals], textposition="outside",
                hovertemplate=f"<b>{m}</b><br>%{{x}}<br>Ann. Active vs 70/30: %{{y:+.2f}}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.1)
    _apply_clean_layout(
        fig,
        title="Conditional Annualized Active Return vs. 70/30 by ML-Detected Regime",
        xaxis_title="Detected Macro Regime (Monthly GMM)",
        yaxis_title="Annualized Active Return (%)",
        height=400,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_monthly_anomaly_timeline_chart(anom_out: calc.MLAnomalyOutput) -> go.Figure:
    """Timeline of monthly Isolation Forest anomaly stress score with flagged tail events."""
    df = anom_out.timeline_df
    flagged = df[df["Anomaly_Flag"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"], y=df["Anomaly_Score"], mode="lines", name="Anomaly Stress Score",
            line=dict(color="#475569", width=1.8),
            hovertemplate="%{x|%Y-%m}<br>Stress Score: %{y:+.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=flagged["Date"], y=flagged["Anomaly_Score"], mode="markers", name="Flagged Tail Anomaly",
            marker=dict(color="#dc2626", size=9, symbol="circle", line=dict(color="white", width=1)),
            customdata=np.stack(
                [flagged["Public Equities"] * 100, flagged["Government Bond"] * 100, flagged["Commodity"] * 100],
                axis=-1,
            ),
            hovertemplate=(
                "<b>ANOMALY: %{x|%Y-%m}</b><br>Score: %{y:+.3f}<br>"
                "Equities: %{customdata[0]:+.1f}% | Bonds: %{customdata[1]:+.1f}% | Comm: %{customdata[2]:+.1f}%<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#dc2626", annotation_text="Anomaly Threshold (> 0)")
    _apply_clean_layout(
        fig,
        title="Monthly Isolation Forest Tail-Risk & Market Dislocation Signal",
        xaxis_title="Month",
        yaxis_title="Anomaly Score (> 0 = Flagged)",
        height=400,
    )
    return fig


def make_monthly_rf_driver_chart(drv_out: calc.MLDriverOutput, mix_names: List[str]) -> go.Figure:
    """Grouped bar chart of Random Forest feature importance explaining rolling 12M active returns."""
    fig = go.Figure()
    feats = drv_out.importance_df["Feature"].unique().tolist()
    for m in mix_names:
        sub = drv_out.importance_df[drv_out.importance_df["Portfolio"] == m].set_index("Feature").reindex(feats)
        fig.add_trace(
            go.Bar(
                x=feats, y=sub["Importance"].values * 100.0,
                name=f"{m} (R²={drv_out.r2_scores[m]:.2f})",
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                hovertemplate=f"<b>{m}</b><br>%{{x}}: %{{y:.1f}}% importance<extra></extra>",
            )
        )
    _apply_clean_layout(
        fig,
        title="Random Forest Signal Drivers: What Explains Rolling 12M Active Return?",
        xaxis_title="Observable Monthly Macro / Market Signal",
        yaxis_title="Feature Importance (%)",
        height=400,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_monthly_pca_exposure_chart(pca_out: calc.MLPCAOutput) -> go.Figure:
    """Grouped bar chart showing hidden monthly orthogonal PCA factor loadings per portfolio."""
    exp_df = pca_out.portfolio_exposures_df
    fig = go.Figure()
    for p in exp_df.index:
        short_lbl = "70/30 Ref (Mo.)" if p == calc.REFERENCE_PROXY_COL else p
        fig.add_trace(
            go.Bar(
                x=exp_df.columns.tolist(), y=exp_df.loc[p].values, name=short_lbl,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                text=[f"{v:+.2f}" for v in exp_df.loc[p].values], textposition="outside",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    _apply_clean_layout(
        fig,
        title=f"Monthly PCA Latent Risk Factor Exposures ({pca_out.explained_variance.sum():.1%} Variance Explained)",
        xaxis_title="Orthogonal Monthly Latent Factor",
        yaxis_title="Portfolio Factor Loading",
        height=410,
    )
    fig.update_layout(barmode="group")
    return fig




def make_tree_bucket_prediction_chart(tree_out: calc.TreeBucketRegressionOutput) -> go.Figure:
    """Bar chart comparing live predicted forward return bucket (1–5) & implied return across portfolios."""
    df = tree_out.summary_df
    ports = df.index.tolist()
    short_p = ["70/30 Ref (Mo.)" if p == calc.REFERENCE_PROXY_COL else p for p in ports]
    ret_col = f"Implied {tree_out.forward_months}M Return"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=short_p,
            y=df["Predicted Bucket (1–5)"].values,
            marker_color=[PORTFOLIO_COLORS.get(p, "#334155") for p in ports],
            text=[
                f"{b:.2f} / 5.0<br>({r:+.2%})"
                for b, r in zip(df["Predicted Bucket (1–5)"].values, df[ret_col].values)
            ],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Predicted Bucket: %{y:.2f} / 5.0<extra></extra>",
        )
    )
    fig.add_hline(y=3.0, line_dash="dash", line_color="#64748b", annotation_text="Neutral Bucket (3.0)")
    _apply_clean_layout(
        fig,
        title=f"Tree Regression Forecast ({tree_out.latest_date.strftime('%b %Y')}): Next-{tree_out.forward_months}M Return Bucket (1=Bear → 5=Bull)",
        xaxis_title="Portfolio",
        yaxis_title="Predicted Return Bucket (1–5)",
        height=390,
        legend_horizontal=False,
    )
    fig.update_yaxes(range=[0.8, 5.4])
    return fig


def make_tree_local_waterfall_chart(
    tree_out: calc.TreeBucketRegressionOutput,
    focus_portfolio: str,
    top_n: int = 8,
) -> go.Figure:
    """Exact additive tree-path Waterfall chart explaining the latest predicted bucket."""
    base_val = float(tree_out.summary_df.loc[focus_portfolio, "Base Bucket"])
    pred_val = float(tree_out.summary_df.loc[focus_portfolio, "Predicted Bucket (1–5)"])

    sub = tree_out.local_contribs_df[tree_out.local_contribs_df["Portfolio"] == focus_portfolio].copy()
    sub["AbsContrib"] = sub["Contribution (Buckets)"].abs()
    sub = sub.sort_values("AbsContrib", ascending=False)

    top_df = sub.head(top_n)
    other_sum = float(sub.iloc[top_n:]["Contribution (Buckets)"].sum()) if len(sub) > top_n else 0.0

    x_labels = ["Base Bucket"] + top_df["Feature"].tolist()
    y_vals = [base_val] + top_df["Contribution (Buckets)"].tolist()
    measures = ["absolute"] + ["relative"] * len(top_df)

    if abs(other_sum) > 1e-4:
        x_labels.append("Other Factors")
        y_vals.append(other_sum)
        measures.append("relative")

    x_labels.append("Final Prediction")
    y_vals.append(pred_val)
    measures.append("total")

    short_p = "70/30 Ref" if focus_portfolio == calc.REFERENCE_PROXY_COL else focus_portfolio
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=[f"{v:.2f}" if m != "relative" else f"{v:+.2f}" for v, m in zip(y_vals, measures)],
            textposition="outside",
            increasing=dict(marker=dict(color="#059669")),
            decreasing=dict(marker=dict(color="#dc2626")),
            totals=dict(marker=dict(color=PORTFOLIO_COLORS.get(focus_portfolio, "#0f172a"))),
            connector=dict(line=dict(color="#cbd5e1", width=1.1)),
        )
    )
    _apply_clean_layout(
        fig,
        title=f"Explainable Tree Waterfall ({short_p}, {tree_out.latest_date.strftime('%b %Y')}): FX, Momentum & Macro Drivers",
        xaxis_title="Factor",
        yaxis_title="Bucket Score (1–5)",
        height=410,
        legend_horizontal=False,
    )
    fig.update_yaxes(range=[0.8, 5.2])
    return fig


def make_tree_global_importance_chart(
    tree_out: calc.TreeBucketRegressionOutput,
    focus_portfolio: str,
) -> go.Figure:
    """Horizontal bar chart of Global Tree Split Importance vs. OOS Permutation Importance."""
    sub = tree_out.global_importance_df[tree_out.global_importance_df["Portfolio"] == focus_portfolio].copy()
    sub = sub.sort_values("Tree Split Importance", ascending=True).tail(10)

    short_p = "70/30 Ref" if focus_portfolio == calc.REFERENCE_PROXY_COL else focus_portfolio
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=sub["Feature"],
            x=sub["Tree Split Importance"] * 100.0,
            name="Tree Split Importance (%)",
            orientation="h",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            y=sub["Feature"],
            x=sub["OOS Perm Importance"] * 100.0,
            name="OOS Permutation Impact",
            orientation="h",
            marker_color="#f59e0b",
        )
    )
    _apply_clean_layout(
        fig,
        title=f"Global Factor Importance ({short_p}): FX, Momentum & Macro Signals",
        xaxis_title="Relative Importance",
        yaxis_title="",
        height=410,
    )
    fig.update_layout(barmode="group")
    return fig


def make_future_econ_regime_chart(
    reg_fut: calc.RegimeFuturePerformanceOutput,
    metric_col: str = "P50 (Median)",
) -> go.Figure:
    """Grouped bar chart of projected future performance across the 4 Economic Regimes."""
    df = reg_fut.econ_future_df
    short_labels = {
        "High Growth / Low Inflation (Goldilocks)": "High Growth / Low Infl.<br>(Goldilocks)",
        "High Growth / High Inflation (Reflation)": "High Growth / High Infl.<br>(Reflation)",
        "Low Growth / Low Inflation (Slowdown)": "Low Growth / Low Infl.<br>(Slowdown)",
        "Low Growth / High Inflation (Stagflation)": "Low Growth / High Infl.<br>(Stagflation)",
    }
    is_active = metric_col in ("Active Median", "Prob Beat 70/30")
    ports = [p for p in df["Portfolio"].unique().tolist() if not (is_active and p == calc.REFERENCE_PROXY_COL)]

    fig = go.Figure()
    for p in ports:
        sub = df[df["Portfolio"] == p].set_index("Regime").reindex(calc.ECON_REGIME_ORDER)
        vals = sub[metric_col].values * 100.0
        short_p = "70/30 Ref (Mo.)" if p == calc.REFERENCE_PROXY_COL else p
        fig.add_trace(
            go.Bar(
                x=[short_labels[r] for r in calc.ECON_REGIME_ORDER],
                y=vals,
                name=short_p,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                text=[f"{v:+.1f}%" if "Prob" not in metric_col else f"{v:.0f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{short_p}</b><br>%{{x}}<br>{metric_col}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    if metric_col == "Prob Beat 70/30":
        fig.add_hline(y=50, line_dash="dash", line_color="#64748b", annotation_text="50% Coin-Flip")
    else:
        fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    _apply_clean_layout(
        fig,
        title=f"Projected {reg_fut.horizon_years}Y Future Performance by Economic Regime — {metric_col}",
        xaxis_title="Future Economic Regime Scenario (Growth × Inflation)",
        yaxis_title=f"{metric_col} (%)",
        height=410,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_future_vol_regime_chart(
    reg_fut: calc.RegimeFuturePerformanceOutput,
    metric_col: str = "P50 (Median)",
) -> go.Figure:
    """Grouped bar chart of projected future performance in Low Vol vs. High Vol regimes."""
    df = reg_fut.vol_future_df
    is_active = metric_col in ("Active Median", "Prob Beat 70/30")
    ports = [p for p in df["Portfolio"].unique().tolist() if not (is_active and p == calc.REFERENCE_PROXY_COL)]

    fig = go.Figure()
    for p in ports:
        sub = df[df["Portfolio"] == p].set_index("Regime").reindex(calc.VOL_REGIME_ORDER)
        vals = sub[metric_col].values * 100.0
        short_p = "70/30 Ref (Mo.)" if p == calc.REFERENCE_PROXY_COL else p
        fig.add_trace(
            go.Bar(
                x=calc.VOL_REGIME_ORDER,
                y=vals,
                name=short_p,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                text=[f"{v:+.1f}%" if "Prob" not in metric_col else f"{v:.0f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{short_p}</b><br>%{{x}}<br>{metric_col}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    if metric_col == "Prob Beat 70/30":
        fig.add_hline(y=50, line_dash="dash", line_color="#64748b", annotation_text="50% Coin-Flip")
    else:
        fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    _apply_clean_layout(
        fig,
        title=f"Projected {reg_fut.horizon_years}Y Future Performance by Volatility Regime — {metric_col}",
        xaxis_title="Future Volatility Regime Scenario (Monthly 6M Realized Vol Split)",
        yaxis_title=f"{metric_col} (%)",
        height=410,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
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


def format_monthly_simulation_table(sim_summary: pd.DataFrame) -> pd.DataFrame:
    display = pd.DataFrame(index=sim_summary.index)
    display["P5 (Bear)"] = sim_summary["P5 (Bear)"].map("{:+.2%}".format)
    display["P25"] = sim_summary["P25"].map("{:+.2%}".format)
    display["P50 (Median)"] = sim_summary["P50 (Median)"].map("{:+.2%}".format)
    display["P75"] = sim_summary["P75"].map("{:+.2%}".format)
    display["P95 (Bull)"] = sim_summary["P95 (Bull)"].map("{:+.2%}".format)
    display["CVaR 95%"] = sim_summary["CVaR 95%"].map("{:+.2%}".format)
    display["Median MaxDD"] = sim_summary["Median MaxDD"].map("{:.2%}".format)
    display["P5 MaxDD (Stress)"] = sim_summary["P5 MaxDD (Stress)"].map("{:.2%}".format)
    display["Prob > 0%"] = sim_summary["Prob > 0%"].map("{:.1%}".format)
    display["Active P5"] = [
        "—" if i == calc.REFERENCE_PROXY_COL else f"{r['Active P5']:+.2%}" for i, r in sim_summary.iterrows()
    ]
    display["Active Median"] = [
        "—" if i == calc.REFERENCE_PROXY_COL else f"{r['Active Median']:+.2%}" for i, r in sim_summary.iterrows()
    ]
    display["Active P95"] = [
        "—" if i == calc.REFERENCE_PROXY_COL else f"{r['Active P95']:+.2%}" for i, r in sim_summary.iterrows()
    ]
    display["Prob Beat 70/30"] = sim_summary["Prob Beat 70/30"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
    return display


# ---------------------------------------------------------------------------
# Main 3-Page Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Asset Mix Evaluation, Forward Ranges & ML Signals",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.title("📊 Asset Mix Lab")
        page = st.radio(
            "Dashboard Navigation (3 Pages)",
            options=[
                "1. Performance, Risk & Mix Profiles (Yearly)",
                "2. Future Gain/Loss Range (Monthly)",
                "3. ML Pattern & Signal Detection (Monthly)",
            ],
            index=0,
        )
        st.divider()

        st.markdown("**Data Cadence by Page**")
        st.caption(
            "• **Page 1:** Yearly CAD Returns + 4 Econ & Vol Regimes\n"
            "• **Page 2:** Monthly CAD Returns (`Monthly_Returns_CAD`)\n"
            "• **Page 3:** Monthly CAD Returns (`Monthly_Returns_CAD`)"
        )
        st.divider()

        period_choice = st.radio(
            "Sample Horizon",
            options=["2009–2025 (17 Full Years / 204 Mos)", "2009–Sep 2026 (Incl. YTD / 213 Mos)"],
            index=1 if not page.startswith("1.") else 0,
        )
        include_ytd = "2026" in period_choice

        prorate_ytd = False
        if include_ytd and page.startswith("1."):
            prorate_ytd = st.checkbox("Prorate 2026 YTD Funding Rate (9/12)", value=False)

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

    # =======================================================================
    # PAGE 1 (YEARLY DATA): Historical Performance, Risk & Mix Profiles
    # =======================================================================
    if page.startswith("1."):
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

        st.title("Page 1 — Historical Performance, Risk & Mix Profiles (Yearly CAD)")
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

        st.plotly_chart(
            make_risk_return_scatter(summary_df, asset_stats_df, rf_geom, selected_portfolios, show_underlying=True),
            use_container_width=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_wealth_chart(wealth_df, selected_portfolios), use_container_width=True)
        with c2:
            st.plotly_chart(make_drawdown_chart(dd_df, selected_portfolios), use_container_width=True)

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

        # Section: FX Contribution to Returns (CAD vs. Local)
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

        # Section: Economic Regimes (4 Quadrants) & Volatility Regimes (High / Low Vol)
        st.divider()
        st.subheader("Economic Regimes (4-Quadrant Growth × Inflation) & Volatility Regimes (High / Low Vol)")
        mo_for_vol = calc.load_monthly_portfolio_data(
            case_study_source=case_source,
            etf_returns_source=etf_source,
            include_ytd=include_ytd,
        )
        p1_regimes = calc.compute_economic_and_vol_regimes(
            dataset.yearly_df, mo_for_vol.monthly_df, dataset.all_portfolios
        )
        st.caption(
            f"Median Thresholds — Growth (ACWI): **{p1_regimes.growth_median:.2%}** | "
            f"Inflation (DBC): **{p1_regimes.inflation_median:.2%}** | "
            f"Realized Annual Volatility (70/30): **{p1_regimes.vol_median:.2%}**"
        )

        reg_view_mode = st.radio(
            "Regime Chart Metric",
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
            st.plotly_chart(
                make_vol_regime_bar_chart(p1_regimes, selected_portfolios, active_mode=False),
                use_container_width=True,
            )
        with vc2:
            st.plotly_chart(
                make_vol_regime_bar_chart(p1_regimes, selected_portfolios, active_mode=True),
                use_container_width=True,
            )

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

    # =======================================================================
    # PAGE 2 (MONTHLY DATA): Future Potential Gain/Loss Range Simulator
    # =======================================================================
    elif page.startswith("2."):
        mo_ds = calc.load_monthly_portfolio_data(
            case_study_source=case_source,
            etf_returns_source=etf_source,
            include_ytd=include_ytd,
        )

        with st.sidebar:
            selected_portfolios = st.multiselect(
                "Portfolios to Display",
                options=mo_ds.all_portfolios,
                default=mo_ds.all_portfolios,
            )
            if not selected_portfolios:
                st.warning("Select at least one portfolio.")
                st.stop()

        selected_mixes = [p for p in selected_portfolios if p in mo_ds.mix_names]

        st.title("Page 2 — Future Potential Gain/Loss Range vs. 70/30 (Monthly CAD)")
        st.caption(
            f"Monthly-Step Multi-Asset Simulation calibrated on {mo_ds.n_months} Months "
            f"({mo_ds.monthly_df['Date'].min().strftime('%b %Y')}–{mo_ds.monthly_df['Date'].max().strftime('%b %Y')}) • "
            "Total & Active Ranges, Intra-Horizon Monthly Max Drawdown & Funding Stress"
        )

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
        with ctrl1:
            horizon = st.selectbox("Forecast Horizon (Years)", options=[1, 3, 5, 10], index=2)
        with ctrl2:
            method_label = st.selectbox(
                "Monthly Simulation Engine",
                options=[
                    "Fat-Tailed Monthly Student-t (df=6)",
                    "Monthly Block Bootstrap (3M Blocks)",
                    "Monthly Gaussian Monte Carlo",
                ],
                index=0,
            )
            method_map = {
                "Fat-Tailed Monthly Student-t (df=6)": "student_t",
                "Monthly Block Bootstrap (3M Blocks)": "block_bootstrap",
                "Monthly Gaussian Monte Carlo": "monte_carlo",
            }
            sim_method = method_map[method_label]
        with ctrl3:
            funding_rate = st.slider(
                "Expected Annual CAD Funding Rate (%)",
                min_value=0.0,
                max_value=6.0,
                value=3.03,
                step=0.10,
                help="Applied monthly as Funding Rate / 12. (2025 = 3.03%; historical avg = 1.44%; 2023 peak = 5.01%)",
            ) / 100.0
        with ctrl4:
            vol_mult = st.slider(
                "Monthly Volatility Stress Multiplier",
                min_value=0.8,
                max_value=1.5,
                value=1.0,
                step=0.05,
            )

        sim = calc.run_monthly_forward_simulation(
            mo_ds.monthly_df,
            mo_ds.weights_df,
            horizon_years=horizon,
            n_sims=10000,
            method=sim_method,
            funding_rate=funding_rate,
            vol_multiplier=vol_mult,
            block_size=3,
        )

        # Top KPI Cards
        kpi_cols = st.columns(len(mo_ds.mix_names))
        for col, m in zip(kpi_cols, mo_ds.mix_names):
            r = sim.summary_df.loc[m]
            with col:
                st.metric(
                    label=f"{m} — {horizon}Y ({horizon * 12}M) Active Median",
                    value=f"{r['Active Median']:+.2%}",
                    delta=f"Beat 70/30: {r['Prob Beat 70/30']:.1%}",
                )
                st.caption(
                    f"Total P5→P95: **{r['P5 (Bear)']:+.1%} to {r['P95 (Bull)']:+.1%}** | "
                    f"Stress P5 MaxDD: **{r['P5 MaxDD (Stress)']:.1%}**"
                )

        st.divider()

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(make_monthly_gain_loss_range_chart(sim, selected_portfolios, active_mode=False), use_container_width=True)
        with r1c2:
            st.plotly_chart(make_monthly_gain_loss_range_chart(sim, selected_portfolios, active_mode=True), use_container_width=True)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            focus_mix = st.selectbox("Select Mix for Monthly Wealth Fan Cone", options=mo_ds.mix_names, index=1)
            st.plotly_chart(make_monthly_wealth_fan_chart(sim, focus_mix), use_container_width=True)
        with r2c2:
            st.plotly_chart(make_monthly_active_distribution_chart(sim, mo_ds.mix_names), use_container_width=True)

        r3c1, r3c2 = st.columns(2)
        with r3c1:
            st.plotly_chart(make_monthly_maxdd_distribution_chart(sim, selected_portfolios), use_container_width=True)
        with r3c2:
            sens_df = calc.compute_monthly_funding_sensitivity(
                mo_ds.monthly_df, mo_ds.weights_df, horizon_years=horizon, method=sim_method
            )
            st.plotly_chart(make_monthly_funding_sensitivity_chart(sens_df, mo_ds.mix_names, horizon), use_container_width=True)

        st.subheader(f"{horizon}-Year ({horizon * 12}-Month) Forward Gain/Loss & Max Drawdown Summary ({method_label}, Funding = {funding_rate:.2%})")
        st.dataframe(format_monthly_simulation_table(sim.summary_df.loc[selected_portfolios]), use_container_width=True)
        st.download_button(
            "Download Monthly Forward Simulation Summary (CSV)",
            data=sim.summary_df.to_csv().encode("utf-8"),
            file_name=f"forward_gain_loss_{horizon}y_monthly_sim.csv",
            mime="text/csv",
        )

    # =======================================================================
    # PAGE 3 (MONTHLY DATA): Machine Learning Pattern & Signal Detection
    # =======================================================================
    else:
        mo_ds = calc.load_monthly_portfolio_data(
            case_study_source=case_source,
            etf_returns_source=etf_source,
            include_ytd=include_ytd,
        )

        st.title("Page 3 — Machine Learning Pattern & Signal Detection (Monthly CAD)")
        st.caption(
            f"scikit-learn Analytics on {mo_ds.n_months} Monthly Observations "
            f"({mo_ds.monthly_df['Date'].min().strftime('%b %Y')}–{mo_ds.monthly_df['Date'].max().strftime('%b %Y')}) • "
            "GMM Macro Regimes, Isolation Forest Anomalies, Random Forest Signal Drivers & PCA"
        )

        regime_out = calc.run_monthly_ml_regime_detection(mo_ds.monthly_df, mo_ds.mix_names)
        anom_out = calc.run_monthly_ml_anomaly_detection(mo_ds.monthly_df)
        drv_out = calc.run_monthly_ml_driver_signals(mo_ds.monthly_df, mo_ds.mix_names)
        pca_out = calc.run_monthly_ml_pca_factors(mo_ds.monthly_df, mo_ds.weights_df)

        curr_perf = regime_out.conditional_perf_df[
            (regime_out.conditional_perf_df["Regime"] == regime_out.latest_regime)
            & (regime_out.conditional_perf_df["Portfolio"].isin(mo_ds.mix_names))
        ].sort_values("Ann. Active vs 70/30", ascending=False)
        top_mix_row = curr_perf.iloc[0]

        # Live ML Signal Banner
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric(
                label=f"Active GMM Regime ({regime_out.latest_date.strftime('%b %Y')})",
                value=regime_out.latest_regime.split(" / ")[0],
                delta=f"Confidence: {regime_out.latest_confidence:.1%}",
                delta_color="off",
            )
        with b2:
            st.metric(
                label="1M Regime Persistence",
                value=f"{regime_out.transition_matrix.loc[regime_out.latest_regime, regime_out.latest_regime]:.1%}",
                delta=regime_out.latest_regime.split(" / ")[-1],
                delta_color="off",
            )
        with b3:
            st.metric(
                label=f"Isolation Forest Tail Stress ({anom_out.latest_date.strftime('%b %Y')})",
                value="ANOMALY" if anom_out.latest_flagged else "Normal",
                delta=f"Score: {anom_out.latest_score:+.3f} ({anom_out.n_flagged}/{mo_ds.n_months} flagged)",
                delta_color="inverse" if anom_out.latest_flagged else "normal",
            )
        with b4:
            st.metric(
                label="Top Mix in Current Regime",
                value=str(top_mix_row["Portfolio"]),
                delta=f"{top_mix_row['Ann. Active vs 70/30']:+.2%}/yr active",
            )

        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_monthly_regime_timeline_chart(regime_out), use_container_width=True)
        with c2:
            st.plotly_chart(make_monthly_regime_conditional_chart(regime_out, mo_ds.mix_names), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(make_monthly_anomaly_timeline_chart(anom_out), use_container_width=True)
        with c4:
            st.plotly_chart(make_monthly_rf_driver_chart(drv_out, mo_ds.mix_names), use_container_width=True)

        c5, c6 = st.columns([1.2, 1.0])
        with c5:
            st.plotly_chart(make_monthly_pca_exposure_chart(pca_out), use_container_width=True)
        with c6:
            st.subheader(f"Live Monthly Macro Signal Scorecard ({drv_out.latest_date.strftime('%b %Y')})")
            sig_disp = drv_out.live_signals_df.copy()
            sig_disp["Latest"] = [
                f"{r['Latest Value']:+.2f}" if r["Is_Corr"] else f"{r['Latest Value']:.2%}"
                for _, r in sig_disp.iterrows()
            ]
            sig_disp["Hist. Mean"] = [
                f"{r['Historical Mean']:+.2f}" if r["Is_Corr"] else f"{r['Historical Mean']:.2%}"
                for _, r in sig_disp.iterrows()
            ]
            sig_disp["Z-Score"] = sig_disp["Z-Score"].map("{:+.2f}σ".format)
            st.dataframe(
                sig_disp[["Macro Signal", "Latest", "Hist. Mean", "Z-Score", "Signal State"]],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Top Flagged Anomaly Months")
            top_a = anom_out.top_anomalies_df.head(5).copy()
            top_a["Month"] = top_a["Date"].dt.strftime("%Y-%m")
            top_a["Score"] = top_a["Anomaly_Score"].map("{:+.3f}".format)
            top_a["Equities"] = top_a["Public Equities"].map("{:+.1%}".format)
            top_a["Bonds"] = top_a["Government Bond"].map("{:+.1%}".format)
            top_a["Commodity"] = top_a["Commodity"].map("{:+.1%}".format)
            st.dataframe(
                top_a[["Month", "Score", "Equities", "Bonds", "Commodity"]],
                use_container_width=True,
                hide_index=True,
            )

        # -------------------------------------------------------------------
        # Section 3B: Tree-Based Explainable Regression for Bucketed Returns
        # -------------------------------------------------------------------
        st.divider()
        st.subheader("🌳 Tree-Based Explainable Regression — Forward Bucketed Returns (FX, Momentum & Macro)")
        tr_c1, tr_c2 = st.columns([1.0, 1.4])
        with tr_c1:
            fwd_months = st.radio(
                "Prediction Horizon (Forward Return Buckets 1–5)",
                options=[3, 6],
                format_func=lambda m: f"Next {m} Months ({'Quarterly' if m == 3 else 'Semi-Annual'})",
                horizontal=True,
            )
        with tr_c2:
            focus_port_tree = st.selectbox(
                "Select Portfolio for Local Tree Waterfall & Feature Importance",
                options=mo_ds.all_portfolios,
                index=1,
            )

        tree_out = calc.run_tree_explainable_bucket_regression(
            mo_ds.monthly_df, mo_ds.all_portfolios, forward_months=fwd_months
        )

        tw1, tw2 = st.columns([1.0, 1.35])
        with tw1:
            st.plotly_chart(make_tree_bucket_prediction_chart(tree_out), use_container_width=True)
        with tw2:
            st.plotly_chart(make_tree_local_waterfall_chart(tree_out, focus_port_tree), use_container_width=True)

        tg1, tg2 = st.columns([1.15, 1.15])
        with tg1:
            st.plotly_chart(make_tree_global_importance_chart(tree_out, focus_port_tree), use_container_width=True)
        with tg2:
            st.write(f"**Explainable Tree Regression Summary (as of {tree_out.latest_date.strftime('%b %Y')})**")
            ret_col = f"Implied {fwd_months}M Return"
            ts_disp = tree_out.summary_df.copy()
            ts_disp["Base Bucket"] = ts_disp["Base Bucket"].map("{:.2f}".format)
            ts_disp["Predicted Bucket (1–5)"] = ts_disp["Predicted Bucket (1–5)"].map("{:.2f}".format)
            ts_disp[ret_col] = ts_disp[ret_col].map("{:+.2%}".format)
            ts_disp["OOS MAE (Buckets)"] = ts_disp["OOS MAE (Buckets)"].map("{:.2f}".format)
            ts_disp["Within-1-Bucket Acc"] = ts_disp["Within-1-Bucket Acc"].map("{:.1%}".format)
            st.dataframe(ts_disp, use_container_width=True)

        # -------------------------------------------------------------------
        # Section 3C: Future Performance Conditional on 4 Economic & Vol Regimes
        # -------------------------------------------------------------------
        st.divider()
        st.subheader("🧭 Regime-Conditioned Future Performance (4 Economic Regimes & High/Low Volatility)")

        rf_c1, rf_c2, rf_c3 = st.columns(3)
        with rf_c1:
            reg_horizon = st.selectbox("Future Regime Forecast Horizon", options=[1, 3, 5], index=0, format_func=lambda y: f"{y}-Year ({y * 12} Months)")
        with rf_c2:
            reg_funding = st.slider("Assumed CAD Funding Rate (%) — Regime Sim", 0.0, 6.0, 3.03, 0.10) / 100.0
        with rf_c3:
            reg_metric = st.selectbox(
                "Regime Chart Metric",
                options=["P50 (Median)", "Active Median", "Prob Beat 70/30", "P5 MaxDD (Stress)"],
                index=0,
            )

        reg_fut = calc.compute_regime_conditioned_future_performance(
            mo_ds.monthly_df,
            mo_ds.weights_df,
            horizon_years=reg_horizon,
            funding_rate=reg_funding,
            n_sims=4000,
        )
        st.caption(
            f"Current Detected Monthly Regimes ({reg_fut.latest_date.strftime('%b %Y')}): "
            f"**{reg_fut.latest_econ_regime}** | **{reg_fut.latest_vol_regime}** "
            f"(6M Vol = {reg_fut.latest_vol_value:.2%} vs. Median {reg_fut.vol_median:.2%})"
        )

        fe1, fe2 = st.columns(2)
        with fe1:
            st.plotly_chart(make_future_econ_regime_chart(reg_fut, metric_col=reg_metric), use_container_width=True)
        with fe2:
            alt_metric = "Active Median" if reg_metric == "P50 (Median)" else "P50 (Median)"
            st.plotly_chart(make_future_econ_regime_chart(reg_fut, metric_col=alt_metric), use_container_width=True)

        fv1, fv2 = st.columns(2)
        with fv1:
            st.plotly_chart(make_future_vol_regime_chart(reg_fut, metric_col=reg_metric), use_container_width=True)
        with fv2:
            st.plotly_chart(make_future_vol_regime_chart(reg_fut, metric_col="P5 MaxDD (Stress)" if reg_metric != "P5 MaxDD (Stress)" else "Active Median"), use_container_width=True)

        with st.expander("View Full Regime-Conditioned Forward Projection Tables (4 Economic + High/Low Vol)"):
            ft1, ft2 = st.columns(2)
            with ft1:
                st.write(f"**4 Economic Regimes ({reg_horizon}Y Projection, Funding={reg_funding:.2%})**")
                ef = reg_fut.econ_future_df.copy()
                for c in ["P5 (Bear)", "P50 (Median)", "P95 (Bull)", "Active Median", "P5 MaxDD (Stress)"]:
                    ef[c] = ef[c].map("{:+.2%}".format)
                ef["Prob Beat 70/30"] = ef["Prob Beat 70/30"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
                st.dataframe(ef, use_container_width=True, hide_index=True)
            with ft2:
                st.write(f"**Volatility Regimes ({reg_horizon}Y Projection, Funding={reg_funding:.2%})**")
                vf = reg_fut.vol_future_df.copy()
                for c in ["P5 (Bear)", "P50 (Median)", "P95 (Bull)", "Active Median", "P5 MaxDD (Stress)"]:
                    vf[c] = vf[c].map("{:+.2%}".format)
                vf["Prob Beat 70/30"] = vf["Prob Beat 70/30"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
                st.dataframe(vf, use_container_width=True, hide_index=True)

        st.divider()

        with st.expander("GMM Regime Centroids, Markov Transition Matrix & Monthly PCA Loadings"):
            ex1, ex2, ex3 = st.columns(3)
            with ex1:
                st.write("**GMM Regime Centroids**")
                st.dataframe(regime_out.centroids_df.style.format("{:.3f}"), use_container_width=True)
            with ex2:
                st.write("**1-Month Regime Transition Matrix**")
                st.dataframe(regime_out.transition_matrix.style.format("{:.1%}"), use_container_width=True)
            with ex3:
                st.write("**Monthly PCA Asset Loadings**")
                st.dataframe(pca_out.asset_loadings_df.style.format("{:+.3f}"), use_container_width=True)


if __name__ == "__main__":
    main()
