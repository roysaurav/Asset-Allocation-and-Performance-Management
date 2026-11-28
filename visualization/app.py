"""Main Multi-Page Streamlit Application Router."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .page_1 import render_page_1
from .page_2 import render_page_2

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
                "Historical Performance, Risk, FX & Regimes",
                "Decision Tree Return-Bucket Forecast (1M / 3M / 6M)",
            ],
            index=0,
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

    if page.startswith("Historical Performance"):
        render_page_1(case_source, etf_source)
    else:
        render_page_2(case_source, etf_source)
