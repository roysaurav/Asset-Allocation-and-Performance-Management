"""Core data loading and portfolio construction for Page 1 (Yearly CAD)."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Dict, List, Union

import numpy as np
import pandas as pd

from .constants import (
    ASSET_DISPLAY_ORDER,
    ASSET_TO_ETF_MAP,
    FUNDING_COL,
    FUNDING_SPREAD_BPS,
    INVESTABLE_ASSETS,
    REFERENCE_COL,
    REFERENCE_PROXY_COL,
    RF_COL,
)
from .models import PortfolioDataset

# ---------------------------------------------------------------------------
# Core Data Loading & Portfolio Construction (Page 1)
# ---------------------------------------------------------------------------
def load_asset_mix_weights(
    case_study_source: Union[str, Path, BinaryIO] = "Case Study.xlsx",
) -> pd.DataFrame:
    """Load portfolio asset mix weights dynamically from the 'Asset Mix' sheet."""
    raw = pd.read_excel(case_study_source, sheet_name="Asset Mix", header=None)

    header_row_idx = None
    for idx in range(len(raw)):
        row_values = [str(v).strip() for v in raw.iloc[idx].tolist() if pd.notna(v)]
        if "Government Bond" in row_values and "Public Equities" in row_values:
            header_row_idx = idx
            break

    if header_row_idx is None:
        raise ValueError("Could not locate asset class header row in 'Asset Mix' sheet.")

    header_series = raw.iloc[header_row_idx]
    valid_col_indices = [i for i, v in enumerate(header_series) if pd.notna(v)]
    name_col_idx = valid_col_indices[0] - 1

    records: List[Dict[str, Any]] = []
    for idx in range(header_row_idx + 1, len(raw)):
        mix_name = raw.iloc[idx, name_col_idx]
        if pd.isna(mix_name) or str(mix_name).strip() == "":
            continue
        row_dict: Dict[str, Any] = {"Portfolio": str(mix_name).strip()}
        for col_idx in valid_col_indices:
            col_name = str(header_series.iloc[col_idx]).strip()
            row_dict[col_name] = float(raw.iloc[idx, col_idx])
        records.append(row_dict)

    weights_df = pd.DataFrame(records).set_index("Portfolio")
    ordered_cols = [c for c in ASSET_DISPLAY_ORDER if c in weights_df.columns]
    return weights_df[ordered_cols]


def load_and_prepare_data(
    case_study_source: Union[str, Path, BinaryIO] = "Case Study.xlsx",
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = False,
    prorate_ytd_funding: bool = False,
) -> PortfolioDataset:
    """Load Excel sheets, align yearly CAD returns, and compute mix returns."""
    weights_df = load_asset_mix_weights(case_study_source)
    ref_df = pd.read_excel(case_study_source, sheet_name="Reference Index and Funding")
    etf_yr = pd.read_excel(etf_returns_source, sheet_name="Yearly_Returns_CAD")

    if len(ref_df) != len(etf_yr):
        raise ValueError(
            f"Row count mismatch between Reference sheet ({len(ref_df)}) "
            f"and Yearly_Returns_CAD ({len(etf_yr)})."
        )

    df = pd.DataFrame(
        {
            "Year": etf_yr["Year"].astype(str).str.strip(),
            "Government Bond": etf_yr[ASSET_TO_ETF_MAP["Government Bond"]].astype(float),
            "Public Equities": etf_yr[ASSET_TO_ETF_MAP["Public Equities"]].astype(float),
            "Commodity": etf_yr[ASSET_TO_ETF_MAP["Commodity"]].astype(float),
            "Alternatives": etf_yr[ASSET_TO_ETF_MAP["Alternatives"]].astype(float),
            "Real Estate": etf_yr[ASSET_TO_ETF_MAP["Real Estate"]].astype(float),
            FUNDING_COL: ref_df["Funding rate (+30bp)"].astype(float),
            REFERENCE_COL: ref_df["70/30 reference portfolio"].astype(float),
        }
    )

    is_ytd_row = df["Year"].str.contains("YTD", case=False, na=False)
    df["Is_YTD"] = is_ytd_row

    if not include_ytd:
        df = df.loc[~df["Is_YTD"]].reset_index(drop=True)
        n_years_cagr = float(len(df))
    else:
        if prorate_ytd_funding and is_ytd_row.any():
            df.loc[df["Is_YTD"], FUNDING_COL] = df.loc[df["Is_YTD"], FUNDING_COL] * (9.0 / 12.0)
        full_years = int((~df["Is_YTD"]).sum())
        ytd_years = 0.75 * int(df["Is_YTD"].sum())
        n_years_cagr = float(full_years + ytd_years)

    spread_series = np.where(
        df["Is_YTD"] & prorate_ytd_funding,
        FUNDING_SPREAD_BPS * (9.0 / 12.0),
        FUNDING_SPREAD_BPS,
    )
    df[RF_COL] = (df[FUNDING_COL] - spread_series).clip(lower=0.0)

    mix_names = weights_df.index.tolist()
    for mix in mix_names:
        w = weights_df.loc[mix]
        df[mix] = sum(df[asset] * float(w[asset]) for asset in weights_df.columns)

    all_portfolios = mix_names + [REFERENCE_COL]

    return PortfolioDataset(
        weights_df=weights_df,
        yearly_df=df,
        mix_names=mix_names,
        all_portfolios=all_portfolios,
        include_ytd=include_ytd,
        prorate_ytd_funding=prorate_ytd_funding,
        n_years_cagr=n_years_cagr,
    )


def load_within_year_realized_vol(
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = False,
) -> pd.Series:
    """Compute within-year annualized realized volatility of the 70/30 proxy from monthly CAD returns."""
    mo = pd.read_excel(etf_returns_source, sheet_name="Monthly_Returns_CAD")
    mo["Date"] = pd.to_datetime(mo["Date"])
    mo["Year_Int"] = mo["Date"].dt.year
    if not include_ytd:
        mo = mo.loc[mo["Year_Int"] <= 2025].copy()
    mo[REFERENCE_PROXY_COL] = (
        0.70 * mo[ASSET_TO_ETF_MAP["Public Equities"]].astype(float)
        + 0.30 * mo[ASSET_TO_ETF_MAP["Government Bond"]].astype(float)
    )
    return mo.groupby("Year_Int")[REFERENCE_PROXY_COL].std(ddof=1) * np.sqrt(12.0)
