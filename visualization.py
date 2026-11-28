"""3-Page Interactive Streamlit Dashboard (100% Yearly CAD Data).

Strictly 3 pages covering:
    Page 1 — Historical Performance, Risk & Mix Profiles vs. 70/30 Reference
    Page 2 — Future Potential Gain/Loss Range Simulator vs. 70/30 Reference
    Page 3 — ML Pattern & Signal Detection (Yearly K-Means, Isolation Forest, RidgeCV/RF, PCA)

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
    "Low-Rate / Steady Growth": "#2563eb",
    "Inflation / Commodity Shock": "#dc2626",
    "Higher-Rate / Equity Boom": "#059669",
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
# PAGE 1 CHARTS: Historical Performance, Risk & Mix Profiles (Yearly CAD)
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
    """Cumulative growth of $100 CAD."""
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
            x=selected_mixes,
            y=up_vals,
            name="Upside Capture",
            marker_color="#10b981",
            text=[f"{v:.1f}%" for v in up_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=selected_mixes,
            y=dn_vals,
            name="Downside Capture",
            marker_color="#ef4444",
            text=[f"{v:.1f}%" for v in dn_vals],
            textposition="outside",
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
            x=selected_mixes,
            y=active_cagr,
            name="Active CAGR (%)",
            marker_color=[PORTFOLIO_COLORS.get(m, "#334155") for m in selected_mixes],
            text=[f"{v:+.2f}%<br>(IR: {r:+.2f})" for v, r in zip(active_cagr, ir)],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=selected_mixes,
            y=te,
            name="Tracking Error (%)",
            marker_color="#94a3b8",
            text=[f"{v:.2f}%" for v in te],
            textposition="outside",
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
                x=mixes,
                y=sub[metric_col].values * 100.0,
                name=asset,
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
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1.0,
        zmax=1.0,
        aspect="auto",
    )
    _apply_clean_layout(fig, "Yearly Return Correlation Matrix (Underlying Asset Classes)", height=380, legend_horizontal=False)
    fig.update_layout(coloraxis_colorbar=dict(title="Corr"))
    return fig


def make_funding_drag_chart(drag_df: pd.DataFrame, mix_names: List[str]) -> go.Figure:
    """Dual-axis chart of explicit annual leverage funding drag & funding rate."""
    fig = go.Figure()
    for m in mix_names:
        fig.add_trace(
            go.Bar(
                x=drag_df["Year"],
                y=drag_df[m] * 100.0,
                name=f"{m} Drag",
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                hovertemplate=f"<b>{m} Drag</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=drag_df["Year"],
            y=drag_df["Funding Rate"] * 100.0,
            name="Funding Rate (+30bp)",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#dc2626", width=2.4),
            marker=dict(size=6),
            hovertemplate="<b>Funding Rate</b><br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    _apply_clean_layout(fig, "Annual Leverage Funding Cost Drag & Funding Rate Trajectory", "Year", "Explicit Return Drag (%)", height=380)
    fig.update_layout(
        barmode="group",
        hovermode="x unified",
        yaxis=dict(ticksuffix="%"),
        yaxis2=dict(title="Funding Rate (%)", overlaying="y", side="right", ticksuffix="%", showgrid=False),
    )
    return fig


# ---------------------------------------------------------------------------
# PAGE 2 CHARTS: Future Potential Gain/Loss Range Simulator (Yearly Data)
# ---------------------------------------------------------------------------
def make_gain_loss_range_chart(sim: calc.SimulationOutput, selected_portfolios: List[str], active_mode: bool = False) -> go.Figure:
    """Horizontal range chart (P5 Bear → Median → P95 Bull) for terminal total or active returns."""
    fig = go.Figure()
    df = sim.summary_df.loc[selected_portfolios]

    for p in reversed(selected_portfolios):
        row = df.loc[p]
        color = PORTFOLIO_COLORS.get(p, "#334155")
        if active_mode:
            if p == calc.REFERENCE_COL:
                continue
            p5, med, p95 = row["Active P5"] * 100, row["Active Median"] * 100, row["Active P95"] * 100
            prob_txt = f"Beat 70/30: {row['Prob Beat 70/30']:.1%}"
        else:
            p5, med, p95 = row["P5 (Bear)"] * 100, row["P50 (Median)"] * 100, row["P95 (Bull)"] * 100
            prob_txt = f"Prob > 0%: {row['Prob > 0%']:.1%}"

        fig.add_trace(
            go.Scatter(
                x=[p5, p95],
                y=[p, p],
                mode="lines",
                line=dict(color=_hex_to_rgba(color, 0.35), width=14),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p5, med, p95],
                y=[p, p, p],
                mode="markers+text",
                name=p,
                showlegend=False,
                marker=dict(
                    size=[11, 15, 11],
                    symbol=["triangle-left", "diamond", "triangle-right"],
                    color=["#dc2626", color, "#059669"],
                    line=dict(color="white", width=1.2),
                ),
                text=[f"{p5:+.1f}%", f"{med:+.1f}%", f"{p95:+.1f}%"],
                textposition=["bottom center", "top center", "bottom center"],
                textfont=dict(size=10, color="#1e293b"),
                hovertemplate=f"<b>{p}</b> ({prob_txt})<br>Value: %{{x:+.2f}}%<extra></extra>",
            )
        )

    fig.add_vline(x=0, line_dash="dash", line_color="#64748b", line_width=1.2)
    title = (
        f"{sim.horizon_years}-Year Active Gain/Loss Range vs. 70/30 (P5 → Median → P95)"
        if active_mode
        else f"{sim.horizon_years}-Year Cumulative Total Return Range (P5 → Median → P95)"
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


def make_wealth_fan_chart(sim: calc.SimulationOutput, focus_mix: str) -> go.Figure:
    """Multi-year $100 wealth fan cone comparing focus mix vs. 70/30 Reference."""
    fig = go.Figure()
    mix_fan = sim.fan_df[sim.fan_df["Portfolio"] == focus_mix]
    ref_fan = sim.fan_df[sim.fan_df["Portfolio"] == calc.REFERENCE_COL]
    color = PORTFOLIO_COLORS.get(focus_mix, "#2563eb")
    yrs = mix_fan["Year"].values

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([yrs, yrs[::-1]]),
            y=np.concatenate([mix_fan["P95"].values, mix_fan["P5"].values[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(color, 0.14),
            line=dict(color="rgba(255,255,255,0)"),
            name=f"{focus_mix} P5–P95",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([yrs, yrs[::-1]]),
            y=np.concatenate([mix_fan["P75"].values, mix_fan["P25"].values[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(color, 0.28),
            line=dict(color="rgba(255,255,255,0)"),
            name=f"{focus_mix} P25–P75",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=yrs, y=mix_fan["P50"], mode="lines+markers", name=f"{focus_mix} Median",
            line=dict(color=color, width=3),
            hovertemplate=f"<b>{focus_mix} Median</b><br>Year %{{x}}: $%{{y:.1f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=yrs, y=ref_fan["P50"], mode="lines+markers", name="70/30 Median",
            line=dict(color="#0f172a", width=2.5, dash="dash"),
            hovertemplate="<b>70/30 Median</b><br>Year %{x}: $%{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=yrs, y=ref_fan["P5"], mode="lines", name="70/30 P5 Bear",
            line=dict(color="#64748b", width=1.6, dash="dot"),
            hovertemplate="<b>70/30 P5</b><br>Year %{x}: $%{y:.1f}<extra></extra>",
        )
    )
    _apply_clean_layout(
        fig,
        title=f"{sim.horizon_years}-Year Projected Wealth Cone ($100 Start): {focus_mix} vs. 70/30",
        xaxis_title="Forecast Horizon (Years)",
        yaxis_title="Projected Wealth (CAD)",
        height=410,
    )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickprefix="$")
    return fig


def make_active_distribution_chart(sim: calc.SimulationOutput, mix_names: List[str]) -> go.Figure:
    """Violin plot of terminal active return distributions vs. 70/30 Reference."""
    fig = go.Figure()
    for m in mix_names:
        fig.add_trace(
            go.Violin(
                y=sim.terminal_active[m] * 100.0,
                name=m,
                box_visible=True,
                meanline_visible=True,
                fillcolor=_hex_to_rgba(PORTFOLIO_COLORS.get(m, "#334155"), 0.35),
                line_color=PORTFOLIO_COLORS.get(m, "#334155"),
                points=False,
            )
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#0f172a", annotation_text="70/30 Breakeven (0%)")
    _apply_clean_layout(
        fig,
        title=f"{sim.horizon_years}-Year Active Return Distribution (Mix − 70/30, {sim.n_sims:,} Paths)",
        xaxis_title="Portfolio Mix",
        yaxis_title="Cumulative Active Gain / Loss (%)",
        height=410,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_funding_sensitivity_chart(sens_df: pd.DataFrame, mix_names: List[str], horizon_years: int) -> go.Figure:
    """Line chart showing Probability of Beating 70/30 across forward funding rates (0.5%–6%)."""
    fig = go.Figure()
    for m in mix_names:
        sub = sens_df[sens_df["Portfolio"] == m]
        fig.add_trace(
            go.Scatter(
                x=sub["Funding Rate"] * 100.0,
                y=sub["Prob Beat 70/30"] * 100.0,
                mode="lines+markers",
                name=m,
                line=dict(color=PORTFOLIO_COLORS.get(m, "#334155"), width=2.8),
                marker=dict(size=7),
                customdata=sub["Active Median"].values * 100.0,
                hovertemplate=(
                    f"<b>{m}</b><br>Funding Rate: %{{x:.2f}}%<br>"
                    "Prob Beat 70/30: %{y:.1f}%<br>Median Active: %{customdata:+.2f}%<extra></extra>"
                ),
            )
        )
    fig.add_hline(y=50, line_dash="dash", line_color="#64748b", annotation_text="50% Coin-Flip")
    _apply_clean_layout(
        fig,
        title=f"Funding Rate Stress Test: {horizon_years}-Year Probability of Beating 70/30",
        xaxis_title="Assumed Annual Leverage Funding Rate (%)",
        yaxis_title="Probability of Beating 70/30 (%)",
        height=400,
    )
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    return fig


# ---------------------------------------------------------------------------
# PAGE 3 CHARTS: Yearly ML Pattern & Signal Detection (scikit-learn)
# ---------------------------------------------------------------------------
def make_yearly_regime_timeline_chart(regime_out: calc.YearlyMLRegimeOutput) -> go.Figure:
    """Bar chart of 70/30 Reference annual returns colored by K-Means detected macro regime."""
    df = regime_out.timeline_df
    fig = go.Figure()
    for lbl in calc.YEARLY_REGIME_ORDER:
        sub = df[df["Regime"] == lbl]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=sub["Year"],
                y=sub[calc.REFERENCE_COL] * 100.0,
                name=lbl,
                marker_color=REGIME_COLORS[lbl],
                customdata=np.stack(
                    [sub["Public Equities"] * 100, sub["Government Bond"] * 100, sub["Commodity"] * 100, sub[calc.FUNDING_COL] * 100],
                    axis=-1,
                ),
                hovertemplate=(
                    f"<b>%{{x}} — {lbl}</b><br>"
                    "70/30 Return: %{y:+.2f}%<br>"
                    "Equities: %{customdata[0]:+.1f}% | Bonds: %{customdata[1]:+.1f}%<br>"
                    "Commodities: %{customdata[2]:+.1f}% | Funding: %{customdata[3]:.2f}%<extra></extra>"
                ),
            )
        )
    _apply_clean_layout(
        fig,
        title="Yearly ML Macro Regimes (K-Means Clustering on Yearly Returns & Funding)",
        xaxis_title="Calendar Year",
        yaxis_title="70/30 Reference Annual Return (%)",
        height=400,
    )
    fig.update_xaxes(categoryorder="array", categoryarray=df["Year"].tolist())
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_yearly_regime_conditional_chart(regime_out: calc.YearlyMLRegimeOutput, mix_names: List[str]) -> go.Figure:
    """Grouped bar chart of average annual active return vs. 70/30 inside each yearly ML regime."""
    perf = regime_out.conditional_perf_df
    fig = go.Figure()
    for m in mix_names:
        sub = perf[perf["Portfolio"] == m].set_index("Regime").reindex(calc.YEARLY_REGIME_ORDER)
        vals = sub["Mean Active vs 70/30"].values * 100.0
        fig.add_trace(
            go.Bar(
                x=calc.YEARLY_REGIME_ORDER,
                y=vals,
                name=m,
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                text=[f"{v:+.2f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{m}</b><br>%{{x}}<br>Mean Annual Active: %{{y:+.2f}}%<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.1)
    _apply_clean_layout(
        fig,
        title="Mean Annual Active Return vs. 70/30 by ML-Detected Yearly Regime",
        xaxis_title="Detected Yearly Macro Regime",
        yaxis_title="Mean Annual Active Return (%)",
        height=400,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_yearly_anomaly_chart(anom_out: calc.YearlyMLAnomalyOutput) -> go.Figure:
    """Bar/marker chart of yearly Isolation Forest tail-anomaly scores."""
    df = anom_out.timeline_df
    bar_colors = ["#dc2626" if flag else "#94a3b8" for flag in df["Anomaly_Flag"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Year"],
            y=df["Anomaly_Score"],
            marker_color=bar_colors,
            name="Anomaly Score",
            customdata=np.stack(
                [df["Public Equities"] * 100, df["Government Bond"] * 100, df["Commodity"] * 100, df[calc.FUNDING_COL] * 100],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{x}</b><br>Isolation Forest Score: %{y:+.3f}<br>"
                "Equities: %{customdata[0]:+.1f}% | Bonds: %{customdata[1]:+.1f}%<br>"
                "Commodity: %{customdata[2]:+.1f}% | Funding: %{customdata[3]:.2f}%<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#dc2626", annotation_text="Anomaly Threshold (> 0 = Flagged)")
    _apply_clean_layout(
        fig,
        title="Yearly Outlier & Tail-Risk Detection (Isolation Forest, Red = Flagged)",
        xaxis_title="Calendar Year",
        yaxis_title="Anomaly Score (> 0 = Flagged)",
        height=400,
    )
    return fig


def make_yearly_driver_chart(drv_out: calc.YearlyMLDriverOutput, mix_names: List[str]) -> go.Figure:
    """Grouped bar chart of RidgeCV (LOOCV) standardized macro signal sensitivities."""
    fig = go.Figure()
    signals = drv_out.sensitivity_df["Macro Signal"].unique().tolist()
    for m in mix_names:
        sub = drv_out.sensitivity_df[drv_out.sensitivity_df["Portfolio"] == m].set_index("Macro Signal").reindex(signals)
        vals = sub["Active Impact (+1σ)"].values * 100.0
        fig.add_trace(
            go.Bar(
                x=signals,
                y=vals,
                name=f"{m} (LOOCV R²={drv_out.loocv_r2[m]:.2f})",
                marker_color=PORTFOLIO_COLORS.get(m, "#334155"),
                text=[f"{v:+.2f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{m}</b><br>%{{x}} (+1σ): %{{y:+.2f}}% active return<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    _apply_clean_layout(
        fig,
        title="Yearly Macro Signal Sensitivities (RidgeCV + LOOCV Active Impact per +1σ)",
        xaxis_title="Macro Signal (+1 Std. Dev. Annual Move)",
        yaxis_title="Impact on Annual Active Return vs. 70/30 (%)",
        height=400,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def make_yearly_pca_chart(pca_out: calc.YearlyMLPCAOutput) -> go.Figure:
    """Grouped bar chart of portfolio exposures onto yearly orthogonal PCA risk factors."""
    exp_df = pca_out.portfolio_exposures_df
    fig = go.Figure()
    for p in exp_df.index:
        fig.add_trace(
            go.Bar(
                x=exp_df.columns.tolist(),
                y=exp_df.loc[p].values,
                name=p,
                marker_color=PORTFOLIO_COLORS.get(p, "#334155"),
                text=[f"{v:+.2f}" for v in exp_df.loc[p].values],
                textposition="outside",
            )
        )
    fig.add_hline(y=0, line_color="#0f172a", line_width=1.0)
    _apply_clean_layout(
        fig,
        title=f"Yearly PCA Latent Risk Factor Exposures ({pca_out.explained_variance.sum():.1%} Variance Explained)",
        xaxis_title="Orthogonal Yearly Latent Factor",
        yaxis_title="Portfolio Factor Loading",
        height=410,
    )
    fig.update_layout(barmode="group")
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


def format_simulation_table(sim_summary: pd.DataFrame) -> pd.DataFrame:
    display = pd.DataFrame(index=sim_summary.index)
    display["P5 (Bear Case)"] = sim_summary["P5 (Bear)"].map("{:+.2%}".format)
    display["P25"] = sim_summary["P25"].map("{:+.2%}".format)
    display["P50 (Median)"] = sim_summary["P50 (Median)"].map("{:+.2%}".format)
    display["P75"] = sim_summary["P75"].map("{:+.2%}".format)
    display["P95 (Bull Case)"] = sim_summary["P95 (Bull)"].map("{:+.2%}".format)
    display["CVaR 95% (Tail Avg)"] = sim_summary["CVaR 95%"].map("{:+.2%}".format)
    display["Prob > 0%"] = sim_summary["Prob > 0%"].map("{:.1%}".format)
    display["Active P5 vs 70/30"] = [
        "—" if i == calc.REFERENCE_COL else f"{r['Active P5']:+.2%}" for i, r in sim_summary.iterrows()
    ]
    display["Active Median vs 70/30"] = [
        "—" if i == calc.REFERENCE_COL else f"{r['Active Median']:+.2%}" for i, r in sim_summary.iterrows()
    ]
    display["Active P95 vs 70/30"] = [
        "—" if i == calc.REFERENCE_COL else f"{r['Active P95']:+.2%}" for i, r in sim_summary.iterrows()
    ]
    display["Prob Beat 70/30"] = sim_summary["Prob Beat 70/30"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
    return display


# ---------------------------------------------------------------------------
# Main 3-Page Streamlit Application (Strictly 3 Pages, 100% Yearly Data)
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Asset Mix Evaluation, Forward Ranges & ML Signals (Yearly CAD)",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.title("📊 Asset Mix Lab")
        page = st.radio(
            "Dashboard Navigation (3 Pages)",
            options=[
                "1. Performance, Risk & Mix Profiles",
                "2. Future Gain/Loss Range",
                "3. ML Pattern & Signal Detection",
            ],
            index=0,
        )
        st.divider()

        period_choice = st.radio(
            "Yearly Data Window",
            options=["2009–2025 (17 Full Calendar Years)", "2009–2026 YTD (Jan–Sep, 17.75 Years)"],
            index=0,
            help="All 3 pages operate strictly on yearly CAD total returns.",
        )
        include_ytd = "2026 YTD" in period_choice

        prorate_ytd = False
        if include_ytd:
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

    # =======================================================================
    # PAGE 1: Historical Performance, Risk & Mix Profiles vs. 70/30 Reference
    # =======================================================================
    if page.startswith("1."):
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

        # Section 1A: Risk-Return Map, Wealth Curve & Drawdowns
        st.plotly_chart(
            make_risk_return_scatter(summary_df, asset_stats_df, rf_geom, selected_portfolios, show_underlying=True),
            use_container_width=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_wealth_chart(wealth_df, selected_portfolios), use_container_width=True)
        with c2:
            st.plotly_chart(make_drawdown_chart(dd_df, selected_portfolios), use_container_width=True)

        # Section 1B: Benchmark Evaluation vs. 70/30 Reference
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

        # Section 1C: Risk & Return Profiles of Each Mix (Weights, Return Contrib, Euler Risk Contrib, Correlations, Funding Drag)
        st.subheader("Risk & Return Profiles of Each Mix (Attribution & Asset Structure)")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.plotly_chart(
                make_attribution_chart(attrib_df, "Weight", "Asset Weights & Leverage", "Weight (%)"),
                use_container_width=True,
            )
        with a2:
            st.plotly_chart(
                make_attribution_chart(attrib_df, "Return Contribution", "Arithmetic Return Attribution", "Return Contrib (%)"),
                use_container_width=True,
            )
        with a3:
            st.plotly_chart(
                make_attribution_chart(attrib_df, "Pct of Total Risk", "Euler Risk Contribution (% Vol)", "Share of Risk (%)"),
                use_container_width=True,
            )

        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(make_correlation_heatmap(corr_df), use_container_width=True)
        with d2:
            st.plotly_chart(make_funding_drag_chart(drag_df, dataset.mix_names), use_container_width=True)

        # Section 1D: Complete Tables + CSV Downloads
        st.subheader("Complete Performance, Risk & Benchmark Summary Table")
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
                "Download Full Summary Metrics (CSV)",
                data=summary_df.loc[selected_portfolios].to_csv().encode("utf-8"),
                file_name="historical_performance_risk_summary_yearly.csv",
                mime="text/csv",
            )
        with dl2:
            st.download_button(
                "Download Yearly Returns Table (CSV)",
                data=yr_disp.to_csv().encode("utf-8"),
                file_name="yearly_portfolio_returns_cad.csv",
                mime="text/csv",
            )

    # =======================================================================
    # PAGE 2: Future Potential Gain/Loss Range Simulator (Yearly Calibration)
    # =======================================================================
    elif page.startswith("2."):
        st.title("Page 2 — Future Potential Gain/Loss Range vs. 70/30 Reference")
        st.caption("Correlated Yearly Return Simulation • Total & Active Gain/Loss Ranges + Leverage Funding Stress")

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
        with ctrl1:
            horizon = st.selectbox("Forecast Horizon (Years)", options=[1, 3, 5, 10], index=2)
        with ctrl2:
            method_label = st.selectbox(
                "Simulation Engine",
                options=["Fat-Tailed Student-t Monte Carlo", "Historical Bootstrap", "Gaussian Monte Carlo"],
                index=0,
            )
            method_map = {
                "Fat-Tailed Student-t Monte Carlo": "student_t",
                "Historical Bootstrap": "bootstrap",
                "Gaussian Monte Carlo": "monte_carlo",
            }
            sim_method = method_map[method_label]
        with ctrl3:
            funding_rate = st.slider(
                "Expected Annual Funding Rate (%)",
                min_value=0.0,
                max_value=6.0,
                value=3.03,
                step=0.10,
                help="2025 funding rate = 3.03%; 2009–2025 avg = 1.44%; 2023 peak = 5.01%.",
            ) / 100.0
        with ctrl4:
            vol_mult = st.slider(
                "Volatility Stress Multiplier",
                min_value=0.8,
                max_value=1.5,
                value=1.0,
                step=0.05,
            )

        sim = calc.run_forward_simulation(
            dataset.yearly_df,
            dataset.weights_df,
            horizon_years=horizon,
            n_sims=10000,
            method=sim_method,
            funding_rate=funding_rate,
            vol_multiplier=vol_mult,
        )

        kpi_cols = st.columns(len(dataset.mix_names))
        for col, m in zip(kpi_cols, dataset.mix_names):
            r = sim.summary_df.loc[m]
            with col:
                st.metric(
                    label=f"{m} — {horizon}Y Active Median vs 70/30",
                    value=f"{r['Active Median']:+.2%}",
                    delta=f"Beat 70/30: {r['Prob Beat 70/30']:.1%}",
                )
                st.caption(
                    f"Total P5→P95: **{r['P5 (Bear)']:+.1%} to {r['P95 (Bull)']:+.1%}** | "
                    f"Active P5→P95: **{r['Active P5']:+.1%} to {r['Active P95']:+.1%}**"
                )

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(make_gain_loss_range_chart(sim, selected_portfolios, active_mode=False), use_container_width=True)
        with r1c2:
            st.plotly_chart(make_gain_loss_range_chart(sim, selected_portfolios, active_mode=True), use_container_width=True)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            focus_mix = st.selectbox("Select Mix for Wealth Fan Cone", options=dataset.mix_names, index=1)
            st.plotly_chart(make_wealth_fan_chart(sim, focus_mix), use_container_width=True)
        with r2c2:
            st.plotly_chart(make_active_distribution_chart(sim, dataset.mix_names), use_container_width=True)

        sens_df = calc.compute_funding_sensitivity(
            dataset.yearly_df, dataset.weights_df, horizon_years=horizon, method=sim_method
        )
        st.plotly_chart(make_funding_sensitivity_chart(sens_df, dataset.mix_names, horizon), use_container_width=True)

        st.subheader(f"{horizon}-Year Gain/Loss Range Summary ({method_label}, Funding = {funding_rate:.2%})")
        st.dataframe(format_simulation_table(sim.summary_df.loc[selected_portfolios]), use_container_width=True)
        st.download_button(
            "Download Forward Simulation Summary (CSV)",
            data=sim.summary_df.to_csv().encode("utf-8"),
            file_name=f"forward_gain_loss_{horizon}y_yearly.csv",
            mime="text/csv",
        )

    # =======================================================================
    # PAGE 3: ML Pattern & Signal Detection (100% Yearly CAD Data)
    # =======================================================================
    else:
        st.title("Page 3 — Machine Learning Pattern & Signal Detection (Yearly CAD)")
        st.caption(
            f"scikit-learn Analytics strictly on Yearly CAD Data ({len(dataset.yearly_df)} observations) • "
            "K-Means Regimes, Isolation Forest Anomalies, RidgeCV (LOOCV) Signal Drivers & PCA"
        )

        regime_out = calc.run_yearly_ml_regime_detection(dataset.yearly_df, dataset.mix_names)
        anom_out = calc.run_yearly_ml_anomaly_detection(dataset.yearly_df)
        drv_out = calc.run_yearly_ml_driver_signals(dataset.yearly_df, dataset.mix_names)
        pca_out = calc.run_yearly_ml_pca_factors(dataset.yearly_df, dataset.weights_df)

        curr_perf = regime_out.conditional_perf_df[
            (regime_out.conditional_perf_df["Regime"] == regime_out.latest_regime)
            & (regime_out.conditional_perf_df["Portfolio"].isin(dataset.mix_names))
        ].sort_values("Mean Active vs 70/30", ascending=False)
        top_mix_row = curr_perf.iloc[0]

        # Top Macro Driver by mean absolute RidgeCV sensitivity
        top_drv = (
            drv_out.sensitivity_df.assign(AbsImpact=lambda d: d["Active Impact (+1σ)"].abs())
            .groupby("Macro Signal")["AbsImpact"]
            .mean()
            .sort_values(ascending=False)
            .index[0]
        )

        # Live ML Signal Banner
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric(
                label=f"Latest Detected Regime ({regime_out.latest_year})",
                value=regime_out.latest_regime.split(" / ")[0],
                delta=regime_out.latest_regime.split(" / ")[-1],
                delta_color="off",
            )
        with b2:
            st.metric(
                label=f"Isolation Forest Stress ({anom_out.latest_year})",
                value="ANOMALY" if anom_out.latest_flagged else "Normal",
                delta=f"Score: {anom_out.latest_score:+.3f} ({anom_out.n_flagged}/{len(dataset.yearly_df)} flagged)",
                delta_color="inverse" if anom_out.latest_flagged else "normal",
            )
        with b3:
            st.metric(
                label="Top Mix in Latest Regime",
                value=str(top_mix_row["Portfolio"]),
                delta=f"{top_mix_row['Mean Active vs 70/30']:+.2%}/yr active",
            )
        with b4:
            st.metric(
                label="Primary Active-Return Signal",
                value=top_drv.split(" (")[0],
                delta=f"PCA 3-Factor Var: {pca_out.explained_variance.sum():.1%}",
                delta_color="off",
            )

        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_yearly_regime_timeline_chart(regime_out), use_container_width=True)
        with c2:
            st.plotly_chart(make_yearly_regime_conditional_chart(regime_out, dataset.mix_names), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(make_yearly_anomaly_chart(anom_out), use_container_width=True)
        with c4:
            st.plotly_chart(make_yearly_driver_chart(drv_out, dataset.mix_names), use_container_width=True)

        c5, c6 = st.columns([1.2, 1.0])
        with c5:
            st.plotly_chart(make_yearly_pca_chart(pca_out), use_container_width=True)
        with c6:
            st.subheader(f"Latest Yearly Signal Scorecard ({drv_out.latest_year})")
            sig_disp = drv_out.live_signals_df.copy()
            sig_disp["Latest"] = sig_disp["Latest Value"].map("{:.2%}".format)
            sig_disp["Hist. Mean"] = sig_disp["Historical Mean"].map("{:.2%}".format)
            sig_disp["Z-Score"] = sig_disp["Z-Score"].map("{:+.2f}σ".format)
            st.dataframe(
                sig_disp[["Macro Signal", "Latest", "Hist. Mean", "Z-Score", "Signal State"]],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Top Anomalous Years (Isolation Forest)")
            top_a = anom_out.top_anomalies_df.head(5).copy()
            top_a["Score"] = top_a["Anomaly_Score"].map("{:+.3f}".format)
            top_a["Flag"] = top_a["Anomaly_Flag"].map(lambda x: "FLAGGED" if x else "Normal")
            top_a["Equities"] = top_a["Public Equities"].map("{:+.1%}".format)
            top_a["Bonds"] = top_a["Government Bond"].map("{:+.1%}".format)
            top_a["Commodity"] = top_a["Commodity"].map("{:+.1%}".format)
            st.dataframe(
                top_a[["Year", "Score", "Flag", "Equities", "Bonds", "Commodity"]],
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Yearly ML Regime Centroids & Conditional Performance Details"):
            rc1, rc2 = st.columns(2)
            with rc1:
                st.write("**K-Means Regime Centroids (Yearly Means)**")
                st.dataframe(regime_out.centroids_df.style.format("{:.2%}"), use_container_width=True)
            with rc2:
                st.write("**PCA Asset Factor Loadings (Yearly Returns)**")
                st.dataframe(pca_out.asset_loadings_df.style.format("{:+.3f}"), use_container_width=True)


if __name__ == "__main__":
    main()
