"""Page 2 Renderer — Decision Tree Return-Bucket Forecast (1M, 3M & 6M)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

import calculations as calc
from .charts_page2 import (
    make_bucket_predictions_timeline_chart,
    make_confusion_matrix_heatmap,
    make_decision_tree_diagram,
    make_factor_group_share_chart,
    make_feature_importance_chart,
    make_horizon_accuracy_comparison_chart,
    make_horizon_bucket_probabilities_chart,
)
from .tables import format_horizon_summary_table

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

    st.title("Decision Tree Return-Bucket Forecast (1M / 3M / 6M)")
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
        st.subheader("Model Controls")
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
