"""Plotly chart builders for Page 2 (Decision Tree Return-Bucket Forecast)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import calculations as calc
from .theme import BUCKET_COLORS, FACTOR_GROUP_COLORS, HORIZON_COLORS, _apply_clean_layout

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
