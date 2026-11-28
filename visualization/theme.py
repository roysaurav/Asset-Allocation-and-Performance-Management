"""Color palettes and Plotly layout styling helpers."""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go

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
