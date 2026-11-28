"""Portfolio Analytics Engine: Page 1 (Yearly CAD) & Page 2 (Monthly Decision Tree Return-Bucket Forecast).

Reads `Case Study.xlsx` and `etf_monthly_and_yearly_total_returns.xlsx` to power:

Page 1 — Historical Performance, Risk, Attribution, FX & Regimes (Yearly CAD):
- Historical Performance, Risk & Benchmark Efficiency Metrics
- Return & Euler Risk Contribution Attribution
- Unhedged USD/CAD FX Return Contribution (Local vs. CAD)
- 4-Quadrant Economic Regimes (Growth × Inflation) & High/Low Volatility Regimes

Page 2 — Multi-Horizon Decision Tree Return-Bucket Forecast (1M, 3M, 6M):
- Point-in-time FX, Momentum, Volatility, Drawdown & Macro/Cross-Asset factor engineering
- Discrete 5-bucket forward return classification: (-6%, -3%, 0%, +3%, +6%)
- Custom Lookback Start & End Date windowing with strict anti-leakage target settling & purged chronological train/test splits
- Live forward 1M / 3M / 6M bucket forecasts, class probabilities, decision paths, feature importances & tree structure
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text


ASSET_TO_ETF_MAP: Dict[str, str] = {
    "Government Bond": "XGB.TO",
    "Public Equities": "ACWI",
    "Commodity": "DBC",
    "Alternatives": "ALT_EW_CAD",
    "Real Estate": "RWO",
}

ASSET_TO_ETF_LOCAL_MAP: Dict[str, str] = {
    "Government Bond": "XGB.TO",
    "Public Equities": "ACWI",
    "Commodity": "DBC",
    "Alternatives": "ALT_EW_Local",
    "Real Estate": "RWO",
}

ASSET_DISPLAY_ORDER: List[str] = [
    "Government Bond",
    "Public Equities",
    "Commodity",
    "Alternatives",
    "Real Estate",
    "Cash and Funding",
]

INVESTABLE_ASSETS: List[str] = list(ASSET_TO_ETF_MAP.keys())
USD_ASSETS: List[str] = ["Public Equities", "Commodity", "Alternatives", "Real Estate"]
REFERENCE_COL: str = "70/30 Reference"
REFERENCE_PROXY_COL: str = "70/30 Reference (Monthly Proxy)"
FUNDING_COL: str = "Cash and Funding"
RF_COL: str = "Risk-Free Proxy"
FUNDING_SPREAD_BPS: float = 0.0030  # Funding rate quoted at +30 bps over cash/Rf

ECON_REGIME_ORDER: List[str] = [
    "High Growth / Low Inflation (Goldilocks)",
    "High Growth / High Inflation (Reflation)",
    "Low Growth / Low Inflation (Slowdown)",
    "Low Growth / High Inflation (Stagflation)",
]

VOL_REGIME_ORDER: List[str] = [
    "Low Volatility",
    "High Volatility",
]

# ---------------------------------------------------------------------------
# Page 2 Constants — Return Buckets, Horizons & Factor Definitions
# ---------------------------------------------------------------------------
RETURN_BUCKETS: List[int] = [-6, -3, 0, 3, 6]

BUCKET_SHORT_LABELS: Dict[int, str] = {
    -6: "-6%",
    -3: "-3%",
    0: "0%",
    3: "+3%",
    6: "+6%",
}

BUCKET_RANGE_LABELS: Dict[int, str] = {
    -6: "-6% (< -4.5%)",
    -3: "-3% (-4.5% to -1.5%)",
    0: "0% (-1.5% to +1.5%)",
    3: "+3% (+1.5% to +4.5%)",
    6: "+6% (≥ +4.5%)",
}

PREDICTION_HORIZONS: List[int] = [1, 3, 6]

FACTOR_GROUPS: Dict[str, List[str]] = {
    "FX Factors": [
        "FX_1M_Ret",
        "FX_3M_Mom",
        "FX_6M_Mom",
        "FX_Vol_6M",
        "FX_ZScore_12M",
        "Target_FX_Impact_3M",
    ],
    "Momentum Factors": [
        "Target_Mom_1M",
        "Target_Mom_3M",
        "Target_Mom_6M",
        "Target_Mom_12M",
        "Target_Mom_12_1",
        "Equity_Mom_3M",
        "Equity_Mom_6M",
        "Bond_Mom_3M",
        "Commodity_Mom_3M",
    ],
    "Volatility, Drawdown & Macro": [
        "Target_Vol_3M",
        "Target_Vol_6M",
        "Mkt_Vol_6M",
        "Target_Drawdown_12M",
        "Eq_Bond_Spread_3M",
        "Comm_Bond_Spread_3M",
        "Eq_Bond_Corr_6M",
        "Funding_Rate_Level",
    ],
}

FEATURE_TO_GROUP: Dict[str, str] = {
    feat: grp for grp, feats in FACTOR_GROUPS.items() for feat in feats
}

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "FX_1M_Ret": "USD/CAD 1M Return",
    "FX_3M_Mom": "USD/CAD 3M Momentum",
    "FX_6M_Mom": "USD/CAD 6M Momentum",
    "FX_Vol_6M": "USD/CAD 6M Volatility",
    "FX_ZScore_12M": "USD/CAD 12M Rate Z-Score",
    "Target_FX_Impact_3M": "Target 3M FX Impact (CAD − Local)",
    "Target_Mom_1M": "Target 1M Return",
    "Target_Mom_3M": "Target 3M Momentum",
    "Target_Mom_6M": "Target 6M Momentum",
    "Target_Mom_12M": "Target 12M Momentum",
    "Target_Mom_12_1": "Target 12–1M Momentum",
    "Equity_Mom_3M": "Equity (ACWI) 3M Momentum",
    "Equity_Mom_6M": "Equity (ACWI) 6M Momentum",
    "Bond_Mom_3M": "Gov Bond (XGB) 3M Momentum",
    "Commodity_Mom_3M": "Commodity (DBC) 3M Momentum",
    "Target_Vol_3M": "Target 3M Realized Vol",
    "Target_Vol_6M": "Target 6M Realized Vol",
    "Mkt_Vol_6M": "Market (70/30) 6M Realized Vol",
    "Target_Drawdown_12M": "Target 12M Drawdown",
    "Eq_Bond_Spread_3M": "3M Equity − Bond Spread",
    "Comm_Bond_Spread_3M": "3M Commodity − Bond Spread",
    "Eq_Bond_Corr_6M": "6M Equity–Bond Correlation",
    "Funding_Rate_Level": "CAD Funding Rate Level",
}

NON_PCT_FEATURES: set[str] = {"FX_ZScore_12M", "Eq_Bond_Corr_6M"}


# ---------------------------------------------------------------------------
# Data Containers (Page 1 & Page 2)
# ---------------------------------------------------------------------------
@dataclass
class PortfolioDataset:
    """Yearly inputs and computed yearly portfolio returns."""

    weights_df: pd.DataFrame
    yearly_df: pd.DataFrame
    mix_names: List[str]
    all_portfolios: List[str]
    include_ytd: bool
    prorate_ytd_funding: bool
    n_years_cagr: float


@dataclass
class FXContributionOutput:
    """Yearly FX return contribution analysis (CAD vs. Local)."""

    yearly_fx_df: pd.DataFrame
    summary_df: pd.DataFrame


@dataclass
class RegimeAnalysisOutput:
    """Yearly 4-Quadrant Economic Regimes and High/Low Volatility Regimes."""

    yearly_classified_df: pd.DataFrame
    econ_summary_df: pd.DataFrame
    vol_summary_df: pd.DataFrame
    growth_median: float
    inflation_median: float
    vol_median: float


@dataclass
class MonthlyFactorDataset:
    """Aligned monthly CAD/Local returns, FX rates, funding rates, and portfolio mixes."""

    monthly_df: pd.DataFrame
    weights_df: pd.DataFrame
    mix_names: List[str]
    target_options: List[str]
    min_date: pd.Timestamp
    max_date: pd.Timestamp


@dataclass
class DecisionTreeHorizonResult:
    """Complete Decision Tree training, out-of-sample evaluation, and live forecast for one horizon."""

    horizon_months: int
    target_name: str
    lookback_start: pd.Timestamp
    lookback_end: pd.Timestamp
    effective_start: pd.Timestamp
    effective_end: pd.Timestamp
    feature_names: List[str]
    eval_model: DecisionTreeClassifier
    full_model: DecisionTreeClassifier
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int
    n_test: int
    n_purged: int
    train_accuracy: float
    test_accuracy: float
    test_balanced_accuracy: float
    test_within_one_bucket_acc: float
    test_directional_acc: float
    test_mae_pct: float
    predictions_df: pd.DataFrame
    confusion_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    group_importance_df: pd.DataFrame
    latest_asof_date: pd.Timestamp
    latest_pred_bucket: int
    latest_expected_return_pct: float
    latest_confidence: float
    latest_class_probs: Dict[int, float]
    latest_feature_values: Dict[str, float]
    latest_decision_path: List[str]
    latest_active_node_ids: List[int]
    post_lookback_actual_return: Optional[float]
    post_lookback_actual_bucket: Optional[int]
    tree_rules_text: str
    tree_nodes_df: pd.DataFrame


@dataclass
class DecisionTreeSuiteResult:
    """Multi-horizon (1M, 3M, 6M) Decision Tree return-bucket forecast suite."""

    target_name: str
    lookback_start: pd.Timestamp
    lookback_end: pd.Timestamp
    selected_groups: List[str]
    results_by_horizon: Dict[int, DecisionTreeHorizonResult]
    horizon_summary_df: pd.DataFrame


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


# ---------------------------------------------------------------------------
# Performance, Risk, Attribution, FX & Regime Calculations (Page 1)
# ---------------------------------------------------------------------------
def compute_summary_metrics(
    yearly_df: pd.DataFrame,
    portfolios: List[str],
    n_years_cagr: float,
    reference_col: str = REFERENCE_COL,
    rf_col: str = RF_COL,
) -> pd.DataFrame:
    """Compute absolute and benchmark-relative yearly historical risk/return metrics."""
    ref = yearly_df[reference_col]
    rf = yearly_df[rf_col]
    ref_cum = float((1.0 + ref).prod() - 1.0)
    ref_cagr = float((1.0 + ref_cum) ** (1.0 / n_years_cagr) - 1.0)
    rf_geom = float((1.0 + rf).prod() ** (1.0 / n_years_cagr) - 1.0)

    records: List[Dict[str, Any]] = []
    for p in portfolios:
        r = yearly_df[p]
        cum_ret = float((1.0 + r).prod() - 1.0)
        ending_wealth = 100.0 * (1.0 + cum_ret)
        cagr = float((1.0 + cum_ret) ** (1.0 / n_years_cagr) - 1.0)
        arith_mean = float(r.mean())
        vol = float(r.std(ddof=1))
        downside_dev = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))

        excess_rf = r - rf
        sharpe_arith = float(excess_rf.mean() / vol) if vol > 0 else np.nan
        sharpe_geom = float((cagr - rf_geom) / vol) if vol > 0 else np.nan
        sortino = float(excess_rf.mean() / downside_dev) if downside_dev > 0 else np.nan

        wealth = pd.concat(
            [pd.Series([1.0]), (1.0 + r).cumprod().reset_index(drop=True)],
            ignore_index=True,
        )
        dd = wealth / wealth.cummax() - 1.0
        max_dd = float(dd.min())
        calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan

        best_idx = r.idxmax()
        worst_idx = r.idxmin()
        best_yr_label = f"{r.loc[best_idx]:.2%} ({yearly_df.loc[best_idx, 'Year']})"
        worst_yr_label = f"{r.loc[worst_idx]:.2%} ({yearly_df.loc[worst_idx, 'Year']})"
        pos_count = int((r > 0).sum())
        total_count = int(len(r))

        if p != reference_col:
            active = r - ref
            active_cagr = cagr - ref_cagr
            active_mean = float(active.mean())
            te = float(active.std(ddof=1))
            ir_arith = float(active_mean / te) if te > 0 else np.nan
            ir_cagr = float(active_cagr / te) if te > 0 else np.nan

            corr = float(r.corr(ref))
            cov = float(np.cov(r, ref, ddof=1)[0, 1])
            var_ref = float(np.var(ref, ddof=1))
            beta = float(cov / var_ref) if var_ref > 0 else np.nan
            alpha = float((r - rf).mean() - beta * (ref - rf).mean())

            up_mask = ref > 0
            dn_mask = ref < 0
            up_cap = (
                float(r[up_mask].mean() / ref[up_mask].mean())
                if up_mask.any() and ref[up_mask].mean() != 0
                else np.nan
            )
            dn_cap = (
                float(r[dn_mask].mean() / ref[dn_mask].mean())
                if dn_mask.any() and ref[dn_mask].mean() != 0
                else np.nan
            )
            win_rate = float((r > ref).mean())
        else:
            active_cagr = 0.0
            active_mean = 0.0
            te = 0.0
            ir_arith = np.nan
            ir_cagr = np.nan
            corr = 1.0
            beta = 1.0
            alpha = 0.0
            up_cap = 1.0
            dn_cap = 1.0
            win_rate = np.nan

        records.append(
            {
                "Portfolio": p,
                "Cumulative Return": cum_ret,
                "Ending Wealth ($100)": ending_wealth,
                "CAGR": cagr,
                "Arithmetic Mean": arith_mean,
                "Volatility": vol,
                "Downside Dev (0%)": downside_dev,
                "Sharpe Ratio": sharpe_arith,
                "Sharpe (Geom)": sharpe_geom,
                "Sortino Ratio": sortino,
                "Max Yearly Drawdown": max_dd,
                "Calmar Ratio": calmar,
                "Best Year": best_yr_label,
                "Worst Year": worst_yr_label,
                "Positive Years": f"{pos_count}/{total_count} ({pos_count / total_count:.1%})",
                "Positive Years Pct": pos_count / total_count,
                "Active CAGR": active_cagr,
                "Active Mean": active_mean,
                "Tracking Error": te,
                "Info Ratio (Arith)": ir_arith,
                "Info Ratio (CAGR)": ir_cagr,
                "Correlation": corr,
                "Beta vs 70/30": beta,
                "Jensen Alpha": alpha,
                "Upside Capture": up_cap,
                "Downside Capture": dn_cap,
                "Outperform Years Pct": win_rate,
            }
        )

    return pd.DataFrame(records).set_index("Portfolio")


def compute_wealth_and_drawdowns(
    yearly_df: pd.DataFrame,
    portfolios: List[str],
    initial_value: float = 100.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return cumulative growth of $100 and yearly drawdown tables."""
    labels = ["2008 (Start)"] + yearly_df["Year"].tolist()
    wealth_data: Dict[str, Any] = {"Year": labels}
    dd_data: Dict[str, Any] = {"Year": labels}

    for p in portfolios:
        curve = np.concatenate([[initial_value], initial_value * (1.0 + yearly_df[p].values).cumprod()])
        running_max = np.maximum.accumulate(curve)
        dd = curve / running_max - 1.0
        wealth_data[p] = curve
        dd_data[p] = dd

    return pd.DataFrame(wealth_data), pd.DataFrame(dd_data)


def compute_active_returns(
    yearly_df: pd.DataFrame,
    mix_names: List[str],
    reference_col: str = REFERENCE_COL,
) -> pd.DataFrame:
    """Compute annual active returns (Mix minus 70/30 Reference)."""
    out = pd.DataFrame({"Year": yearly_df["Year"]})
    for m in mix_names:
        out[m] = yearly_df[m] - yearly_df[reference_col]
    return out


def compute_attribution(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
) -> pd.DataFrame:
    """Decompose arithmetic return and Euler risk contribution (volatility) per mix."""
    assets = weights_df.columns.tolist()
    cov_mat = yearly_df[assets].cov().values
    means = yearly_df[assets].mean().values

    rows: List[Dict[str, Any]] = []
    for mix in weights_df.index:
        w = weights_df.loc[mix, assets].values.astype(float)
        port_vol = float(np.sqrt(w @ cov_mat @ w))
        mrc = (cov_mat @ w) / port_vol if port_vol > 0 else np.zeros_like(w)
        rc = w * mrc
        pct_rc = rc / port_vol if port_vol > 0 else np.zeros_like(w)
        ret_contrib = w * means

        for idx, asset in enumerate(assets):
            rows.append(
                {
                    "Portfolio": mix,
                    "Asset": asset,
                    "Weight": float(w[idx]),
                    "Asset Mean Return": float(means[idx]),
                    "Return Contribution": float(ret_contrib[idx]),
                    "Volatility Contribution": float(rc[idx]),
                    "Pct of Total Risk": float(pct_rc[idx]),
                }
            )
    return pd.DataFrame(rows)


def compute_asset_class_stats(
    yearly_df: pd.DataFrame,
    n_years_cagr: float,
    reference_col: str = REFERENCE_COL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute summary stats and correlation matrix for the 5 investable asset classes."""
    rows: List[Dict[str, Any]] = []
    for asset in INVESTABLE_ASSETS:
        r = yearly_df[asset]
        cagr = float((1.0 + r).prod() ** (1.0 / n_years_cagr) - 1.0)
        rows.append(
            {
                "Asset Class": asset,
                "ETF Proxy": ASSET_TO_ETF_MAP[asset],
                "CAGR": cagr,
                "Arithmetic Mean": float(r.mean()),
                "Volatility": float(r.std(ddof=1)),
                "Corr vs 70/30": float(r.corr(yearly_df[reference_col])),
            }
        )
    return pd.DataFrame(rows).set_index("Asset Class"), yearly_df[INVESTABLE_ASSETS].corr()


def compute_funding_drag(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute explicit annual leverage funding drag for each portfolio mix."""
    out = pd.DataFrame(
        {
            "Year": yearly_df["Year"],
            "Funding Rate": yearly_df[FUNDING_COL],
        }
    )
    for mix in weights_df.index:
        w_fund = float(weights_df.loc[mix, FUNDING_COL])
        out[mix] = w_fund * yearly_df[FUNDING_COL]
    return out


def compute_fx_contribution(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = False,
    n_years_cagr: float = 17.0,
) -> FXContributionOutput:
    """Decompose each mix's yearly CAD return into Local Return + FX Contribution."""
    etf_cad = pd.read_excel(etf_returns_source, sheet_name="Yearly_Returns_CAD")
    etf_loc = pd.read_excel(etf_returns_source, sheet_name="Yearly_Returns_Local")

    etf_cad["Year"] = etf_cad["Year"].astype(str).str.strip()
    etf_loc["Year"] = etf_loc["Year"].astype(str).str.strip()

    if not include_ytd:
        mask = ~etf_cad["Year"].str.contains("YTD", case=False, na=False)
        etf_cad = etf_cad.loc[mask].reset_index(drop=True)
        etf_loc = etf_loc.loc[mask].reset_index(drop=True)

    funding = yearly_df[FUNDING_COL].values
    fx_series = etf_cad["USDCAD_FX_Return"].astype(float).values

    yearly_data: Dict[str, Any] = {
        "Year": yearly_df["Year"].values,
        "USDCAD_FX_Return": fx_series,
    }
    summary_rows: List[Dict[str, Any]] = []

    for mix in weights_df.index:
        w = weights_df.loc[mix]
        r_cad = yearly_df[mix].values.astype(float)
        r_loc = (
            sum(etf_loc[ASSET_TO_ETF_LOCAL_MAP[a]].astype(float).values * float(w[a]) for a in INVESTABLE_ASSETS)
            + float(w[FUNDING_COL]) * funding
        )
        r_fx = r_cad - r_loc
        usd_exp = float(sum(float(w[a]) for a in USD_ASSETS))

        yearly_data[f"{mix}_CAD"] = r_cad
        yearly_data[f"{mix}_Local"] = r_loc
        yearly_data[f"{mix}_FX"] = r_fx

        cagr_cad = float((1.0 + r_cad).prod() ** (1.0 / n_years_cagr) - 1.0)
        cagr_loc = float((1.0 + r_loc).prod() ** (1.0 / n_years_cagr) - 1.0)
        fx_cagr_contrib = cagr_cad - cagr_loc

        vol_cad = float(pd.Series(r_cad).std(ddof=1))
        vol_loc = float(pd.Series(r_loc).std(ddof=1))

        best_idx = int(np.argmax(r_fx))
        worst_idx = int(np.argmin(r_fx))

        summary_rows.append(
            {
                "Portfolio": mix,
                "Unhedged USD Exposure": usd_exp,
                "Total CAD CAGR": cagr_cad,
                "Local Return CAGR": cagr_loc,
                "FX CAGR Contribution": fx_cagr_contrib,
                "FX Mean Contrib (Arith)": float(r_fx.mean()),
                "FX Annual Volatility": float(pd.Series(r_fx).std(ddof=1)),
                "Vol Impact (CAD − Local)": vol_cad - vol_loc,
                "Best FX Year": f"{r_fx[best_idx]:+.2%} ({yearly_df['Year'].iloc[best_idx]})",
                "Worst FX Year": f"{r_fx[worst_idx]:+.2%} ({yearly_df['Year'].iloc[worst_idx]})",
            }
        )

    return FXContributionOutput(
        yearly_fx_df=pd.DataFrame(yearly_data),
        summary_df=pd.DataFrame(summary_rows).set_index("Portfolio"),
    )


def compute_economic_and_vol_regimes(
    yearly_df: pd.DataFrame,
    within_year_vol: pd.Series,
    portfolios: List[str],
    reference_col: str = REFERENCE_COL,
) -> RegimeAnalysisOutput:
    """Classify each calendar year into 4 Growth x Inflation regimes and High/Low Vol regimes."""
    df = yearly_df.copy()
    df["Year_Int"] = df["Year"].str.extract(r"(\d{4})")[0].astype(int)
    df["Realized_Vol"] = df["Year_Int"].map(within_year_vol)

    growth_med = float(df["Public Equities"].median())
    infl_med = float(df["Commodity"].median())
    vol_med = float(df["Realized_Vol"].median())

    def _econ_label(row: pd.Series) -> str:
        hi_g = row["Public Equities"] >= growth_med
        hi_i = row["Commodity"] >= infl_med
        if hi_g and not hi_i:
            return "High Growth / Low Inflation (Goldilocks)"
        if hi_g and hi_i:
            return "High Growth / High Inflation (Reflation)"
        if not hi_g and not hi_i:
            return "Low Growth / Low Inflation (Slowdown)"
        return "Low Growth / High Inflation (Stagflation)"

    df["Econ_Regime"] = df.apply(_econ_label, axis=1)
    df["Vol_Regime"] = np.where(df["Realized_Vol"] >= vol_med, "High Volatility", "Low Volatility")

    def _summarize(group_col: str, order: List[str]) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for reg in order:
            sub = df[df[group_col] == reg]
            if sub.empty:
                continue
            yrs_str = ", ".join(sub["Year"].tolist())
            avg_vol = float(sub["Realized_Vol"].mean())
            for p in portfolios:
                mean_r = float(sub[p].mean())
                act_r = float((sub[p] - sub[reference_col]).mean())
                win_r = float((sub[p] > sub[reference_col]).mean()) if p != reference_col else np.nan
                rows.append(
                    {
                        "Regime": reg,
                        "Years Count": len(sub),
                        "Years": yrs_str,
                        "Avg Realized Vol": avg_vol,
                        "Portfolio": p,
                        "Mean Annual Return": mean_r,
                        "Mean Active vs 70/30": act_r,
                        "Beat 70/30 Rate": win_r,
                    }
                )
        return pd.DataFrame(rows)

    return RegimeAnalysisOutput(
        yearly_classified_df=df,
        econ_summary_df=_summarize("Econ_Regime", ECON_REGIME_ORDER),
        vol_summary_df=_summarize("Vol_Regime", VOL_REGIME_ORDER),
        growth_median=growth_med,
        inflation_median=infl_med,
        vol_median=vol_med,
    )


# ---------------------------------------------------------------------------
# Page 2 — Monthly Data Loader, Factor Engineering & Decision Tree Engine
# ---------------------------------------------------------------------------
def _rolling_cum_return(series: pd.Series, window: int) -> pd.Series:
    """Compute trailing compounded cumulative return over `window` months."""
    return (1.0 + series).rolling(window).apply(np.prod, raw=True) - 1.0


def _forward_cum_return(series: pd.Series, horizon: int) -> pd.Series:
    """Compute forward compounded return over months t+1 .. t+horizon."""
    return (1.0 + series).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0


def assign_return_bucket(returns: pd.Series) -> pd.Series:
    """Map continuous returns (decimal) to discrete buckets {-6, -3, 0, +3, +6} (%).

    Uses symmetric nearest-centroid boundaries around (-6%, -3%, 0%, +3%, +6%):
      -6 : r < -4.5%
      -3 : -4.5% <= r < -1.5%
       0 : -1.5% <= r < +1.5%
      +3 : +1.5% <= r < +4.5%
      +6 : r >= +4.5%
    """
    pct = returns.astype(float) * 100.0
    conditions = [
        pct < -4.5,
        (pct >= -4.5) & (pct < -1.5),
        (pct >= -1.5) & (pct < 1.5),
        (pct >= 1.5) & (pct < 4.5),
        pct >= 4.5,
    ]
    buckets = np.select(conditions, RETURN_BUCKETS, default=0)
    return pd.Series(buckets, index=returns.index, dtype=int)


def load_monthly_factor_dataset(
    case_study_source: Union[str, Path, BinaryIO] = "Case Study.xlsx",
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
) -> MonthlyFactorDataset:
    """Load and align monthly CAD/Local asset returns, USD/CAD FX, funding, and portfolio mixes."""
    weights_df = load_asset_mix_weights(case_study_source)
    ref_df = pd.read_excel(case_study_source, sheet_name="Reference Index and Funding")
    mo_cad = pd.read_excel(etf_returns_source, sheet_name="Monthly_Returns_CAD")
    mo_loc = pd.read_excel(etf_returns_source, sheet_name="Monthly_Returns_Local")
    mo_fx = pd.read_excel(etf_returns_source, sheet_name="Monthly_FX_USDCAD")

    mo_cad["Date"] = pd.to_datetime(mo_cad["Date"])
    mo_loc["Date"] = pd.to_datetime(mo_loc["Date"])
    mo_fx["Date"] = pd.to_datetime(mo_fx["Date"])

    mo_cad = mo_cad.sort_values("Date").reset_index(drop=True)
    mo_loc = mo_loc.sort_values("Date").reset_index(drop=True)
    mo_fx = mo_fx.sort_values("Date").reset_index(drop=True)

    df = mo_cad[["Date"]].copy()
    df["Year_Int"] = df["Date"].dt.year

    ref_df["Year_Int"] = ref_df["Year"].astype(str).str.extract(r"(\d{4})")[0].astype(int)
    fund_map = dict(zip(ref_df["Year_Int"], ref_df["Funding rate (+30bp)"].astype(float)))
    df["Funding_Rate_Annual"] = df["Year_Int"].map(fund_map).ffill().bfill()
    df[FUNDING_COL] = (1.0 + df["Funding_Rate_Annual"]) ** (1.0 / 12.0) - 1.0

    # Align monthly CAD and Local returns by Date
    cad_indexed = mo_cad.set_index("Date")
    loc_indexed = mo_loc.set_index("Date")
    for asset, etf in ASSET_TO_ETF_MAP.items():
        df[asset] = df["Date"].map(cad_indexed[etf].astype(float))
        df[f"{asset}_Local"] = df["Date"].map(loc_indexed[ASSET_TO_ETF_LOCAL_MAP[asset]].astype(float))

    # Construct monthly portfolio mixes (CAD & Local)
    mix_names = weights_df.index.tolist()
    for mix in mix_names:
        w = weights_df.loc[mix]
        df[mix] = sum(df[asset] * float(w[asset]) for asset in weights_df.columns)
        df[f"{mix}_Local"] = (
            sum(df[f"{asset}_Local"] * float(w[asset]) for asset in INVESTABLE_ASSETS)
            + float(w[FUNDING_COL]) * df[FUNDING_COL]
        )

    # Monthly 70/30 Reference Proxy (CAD & Local)
    df[REFERENCE_PROXY_COL] = 0.70 * df["Public Equities"] + 0.30 * df["Government Bond"]
    df[f"{REFERENCE_PROXY_COL}_Local"] = (
        0.70 * df["Public Equities_Local"] + 0.30 * df["Government Bond_Local"]
    )

    # Merge USD/CAD FX level and monthly return
    fx_merged = df[["Date"]].merge(
        mo_fx[["Date", "USDCAD_Rate", "USDCAD_Monthly_Return"]],
        on="Date",
        how="left",
    )
    df["USDCAD_Rate"] = fx_merged["USDCAD_Rate"].astype(float).values
    df["USDCAD_Monthly_Return"] = fx_merged["USDCAD_Monthly_Return"].astype(float).values

    target_options = mix_names + [REFERENCE_PROXY_COL] + INVESTABLE_ASSETS

    return MonthlyFactorDataset(
        monthly_df=df,
        weights_df=weights_df,
        mix_names=mix_names,
        target_options=target_options,
        min_date=pd.Timestamp(df["Date"].min()),
        max_date=pd.Timestamp(df["Date"].max()),
    )


def build_factor_matrix(
    monthly_df: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
    """Compute point-in-time FX, Momentum, Volatility, Drawdown, and Macro/Cross-Asset factors."""
    r = monthly_df[target_col].astype(float)
    r_loc = monthly_df[f"{target_col}_Local"].astype(float)
    fx_r = monthly_df["USDCAD_Monthly_Return"].astype(float)
    fx_lvl = monthly_df["USDCAD_Rate"].astype(float)
    eq_r = monthly_df["Public Equities"].astype(float)
    bd_r = monthly_df["Government Bond"].astype(float)
    cm_r = monthly_df["Commodity"].astype(float)
    mkt_r = monthly_df[REFERENCE_PROXY_COL].astype(float)

    wealth = (1.0 + r).cumprod()
    rolling_peak_12m = wealth.rolling(12, min_periods=6).max()

    feat = pd.DataFrame({"Date": monthly_df["Date"]})

    # 1. FX Factors
    feat["FX_1M_Ret"] = fx_r
    feat["FX_3M_Mom"] = _rolling_cum_return(fx_r, 3)
    feat["FX_6M_Mom"] = _rolling_cum_return(fx_r, 6)
    feat["FX_Vol_6M"] = fx_r.rolling(6).std(ddof=1) * np.sqrt(12.0)
    fx_mean_12 = fx_lvl.rolling(12).mean()
    fx_std_12 = fx_lvl.rolling(12).std(ddof=1)
    feat["FX_ZScore_12M"] = (fx_lvl - fx_mean_12) / fx_std_12.replace(0.0, np.nan)
    feat["Target_FX_Impact_3M"] = _rolling_cum_return(r, 3) - _rolling_cum_return(r_loc, 3)

    # 2. Momentum Factors
    feat["Target_Mom_1M"] = r
    feat["Target_Mom_3M"] = _rolling_cum_return(r, 3)
    feat["Target_Mom_6M"] = _rolling_cum_return(r, 6)
    feat["Target_Mom_12M"] = _rolling_cum_return(r, 12)
    feat["Target_Mom_12_1"] = _rolling_cum_return(r.shift(1), 11)
    feat["Equity_Mom_3M"] = _rolling_cum_return(eq_r, 3)
    feat["Equity_Mom_6M"] = _rolling_cum_return(eq_r, 6)
    feat["Bond_Mom_3M"] = _rolling_cum_return(bd_r, 3)
    feat["Commodity_Mom_3M"] = _rolling_cum_return(cm_r, 3)

    # 3. Volatility, Drawdown & Macro / Cross-Asset Factors
    feat["Target_Vol_3M"] = r.rolling(3).std(ddof=1) * np.sqrt(12.0)
    feat["Target_Vol_6M"] = r.rolling(6).std(ddof=1) * np.sqrt(12.0)
    feat["Mkt_Vol_6M"] = mkt_r.rolling(6).std(ddof=1) * np.sqrt(12.0)
    feat["Target_Drawdown_12M"] = wealth / rolling_peak_12m - 1.0
    feat["Eq_Bond_Spread_3M"] = feat["Equity_Mom_3M"] - feat["Bond_Mom_3M"]
    feat["Comm_Bond_Spread_3M"] = feat["Commodity_Mom_3M"] - feat["Bond_Mom_3M"]
    feat["Eq_Bond_Corr_6M"] = eq_r.rolling(6).corr(bd_r)
    feat["Funding_Rate_Level"] = monthly_df["Funding_Rate_Annual"].astype(float)

    return feat


def _format_feature_value(feat_name: str, val: float) -> str:
    """Format a factor value cleanly for human-readable tree rules & hover cards."""
    if feat_name in NON_PCT_FEATURES:
        return f"{val:+.2f}"
    return f"{val:+.2%}"


def _extract_tree_nodes(
    model: DecisionTreeClassifier,
    feature_names: List[str],
    active_node_ids: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Extract a structured node table with non-overlapping (x, y) layout coordinates for Plotly."""
    tree = model.tree_
    classes = [int(c) for c in model.classes_]
    active_set = set(active_node_ids or [])

    # Compute leaf-balanced x positions via post-order traversal
    x_pos: Dict[int, float] = {}
    depth_map: Dict[int, int] = {}
    parent_map: Dict[int, Optional[int]] = {0: None}
    branch_dir: Dict[int, str] = {0: "Root"}
    leaf_counter = [0]

    def _dfs(node_id: int, depth: int) -> float:
        depth_map[node_id] = depth
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:  # leaf
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            x_pos[node_id] = x
            return x
        parent_map[left] = node_id
        parent_map[right] = node_id
        branch_dir[left] = "≤"
        branch_dir[right] = ">"
        lx = _dfs(left, depth + 1)
        rx = _dfs(right, depth + 1)
        x = 0.5 * (lx + rx)
        x_pos[node_id] = x
        return x

    _dfs(0, 0)

    rows: List[Dict[str, Any]] = []
    for nid in range(tree.node_count):
        left = int(tree.children_left[nid])
        right = int(tree.children_right[nid])
        is_leaf = left == right
        counts = tree.value[nid][0]
        total_w = float(counts.sum())
        probs_map = {b: 0.0 for b in RETURN_BUCKETS}
        if total_w > 0:
            for cls_val, cnt in zip(classes, counts):
                probs_map[int(cls_val)] = float(cnt / total_w)

        dom_bucket = max(probs_map.items(), key=lambda kv: kv[1])[0]
        dom_conf = probs_map[dom_bucket]
        exp_ret = sum(b * p for b, p in probs_map.items())

        if not is_leaf:
            feat_idx = int(tree.feature[nid])
            feat_name = feature_names[feat_idx]
            thresh = float(tree.threshold[nid])
            short_feat = FEATURE_DISPLAY_NAMES.get(feat_name, feat_name)
            split_label = f"{short_feat}<br>≤ {_format_feature_value(feat_name, thresh)}"
            rule_text = f"{short_feat} ≤ {_format_feature_value(feat_name, thresh)}"
        else:
            feat_name = "Leaf"
            thresh = np.nan
            split_label = f"<b>{BUCKET_SHORT_LABELS[dom_bucket]}</b><br>n={int(tree.n_node_samples[nid])} ({dom_conf:.0%})"
            rule_text = f"Leaf Prediction: {BUCKET_SHORT_LABELS[dom_bucket]}"

        prob_summary = " | ".join(
            f"{BUCKET_SHORT_LABELS[b]}: {probs_map[b]:.0%}" for b in RETURN_BUCKETS
        )

        rows.append(
            {
                "node_id": nid,
                "parent_id": parent_map.get(nid),
                "branch": branch_dir.get(nid, ""),
                "depth": depth_map[nid],
                "x": x_pos[nid],
                "y": -float(depth_map[nid]),
                "is_leaf": is_leaf,
                "is_active": nid in active_set,
                "feature": feat_name,
                "threshold": thresh,
                "n_samples": int(tree.n_node_samples[nid]),
                "impurity": float(tree.impurity[nid]),
                "dom_bucket": int(dom_bucket),
                "dom_conf": float(dom_conf),
                "expected_return_pct": float(exp_ret),
                "node_label": split_label,
                "rule_text": rule_text,
                "prob_summary": prob_summary,
            }
        )

    return pd.DataFrame(rows)


def _trace_decision_path(
    model: DecisionTreeClassifier,
    x_row: pd.DataFrame,
    feature_names: List[str],
) -> Tuple[List[int], List[str]]:
    """Trace human-readable step-by-step decision rules for a single observation."""
    tree = model.tree_
    node_indicator = model.decision_path(x_row)
    node_ids = node_indicator.indices.tolist()
    steps: List[str] = []

    for idx, nid in enumerate(node_ids):
        if tree.children_left[nid] == tree.children_right[nid]:
            counts = tree.value[nid][0]
            probs = counts / counts.sum() if counts.sum() > 0 else counts
            best_idx = int(np.argmax(probs))
            pred_b = int(model.classes_[best_idx])
            steps.append(
                f"Leaf #{nid} (n={int(tree.n_node_samples[nid])}): Predict **{BUCKET_SHORT_LABELS[pred_b]}** "
                f"(confidence {probs[best_idx]:.1%})"
            )
        else:
            feat_idx = int(tree.feature[nid])
            feat_name = feature_names[feat_idx]
            disp_name = FEATURE_DISPLAY_NAMES.get(feat_name, feat_name)
            thresh = float(tree.threshold[nid])
            val = float(x_row[feat_name].iloc[0])
            op = "≤" if val <= thresh else ">"
            steps.append(
                f"Step {idx + 1}: **{disp_name}** = `{_format_feature_value(feat_name, val)}` "
                f"{op} `{_format_feature_value(feat_name, thresh)}`"
            )

    return node_ids, steps


def run_decision_tree_for_horizon(
    monthly_dataset: MonthlyFactorDataset,
    target_name: str,
    horizon_months: int,
    lookback_start: Union[str, pd.Timestamp],
    lookback_end: Union[str, pd.Timestamp],
    selected_groups: Optional[List[str]] = None,
    max_depth: int = 4,
    min_samples_leaf: int = 6,
    train_ratio: float = 0.75,
    class_weight: Optional[str] = None,
    random_state: int = 42,
) -> DecisionTreeHorizonResult:
    """Train, validate (purged chronological split), and forecast bucketed returns for one horizon."""
    start_dt = pd.Timestamp(lookback_start)
    end_dt = pd.Timestamp(lookback_end)
    if start_dt >= end_dt:
        raise ValueError("Lookback Start Date must be earlier than Lookback End Date.")

    groups = selected_groups if selected_groups else list(FACTOR_GROUPS.keys())
    feature_names: List[str] = []
    for g in groups:
        feature_names.extend(FACTOR_GROUPS.get(g, []))
    if not feature_names:
        raise ValueError("Select at least one factor group.")

    df = monthly_dataset.monthly_df
    feat_df = build_factor_matrix(df, target_name)

    fwd_ret = _forward_cum_return(df[target_name].astype(float), horizon_months)
    fwd_end_date = df["Date"].shift(-horizon_months)

    work = feat_df[["Date"] + feature_names].copy()
    work["Actual_Return"] = fwd_ret
    work["Target_End_Date"] = fwd_end_date

    # Strict no-leakage filtering:
    # Features observed on Date >= start_dt, and forward target settles on or before end_dt
    labeled = work.dropna(subset=feature_names + ["Actual_Return"]).copy()
    labeled = labeled[
        (labeled["Date"] >= start_dt) & (labeled["Target_End_Date"] <= end_dt)
    ].reset_index(drop=True)

    if len(labeled) < max(24, min_samples_leaf * 3):
        raise ValueError(
            f"Not enough settled observations ({len(labeled)}) in {start_dt.strftime('%Y-%m-%d')} to "
            f"{end_dt.strftime('%Y-%m-%d')} for the {horizon_months}M horizon. "
            "Please widen the Lookback Start/End Date window or reduce Min Samples per Leaf."
        )

    labeled["Actual_Bucket"] = assign_return_bucket(labeled["Actual_Return"])

    # Purged chronological Train / Test split (eliminates multi-month overlap leakage)
    split_idx = int(len(labeled) * train_ratio)
    split_idx = max(min_samples_leaf * 2, min(split_idx, len(labeled) - 6))
    first_test_dt = labeled.loc[split_idx, "Date"]

    raw_train = labeled.iloc[:split_idx].copy()
    train_df = raw_train[raw_train["Target_End_Date"] <= first_test_dt].copy()
    n_purged = int(len(raw_train) - len(train_df))
    test_df = labeled.iloc[split_idx:].copy()

    if len(train_df) < max(12, min_samples_leaf * 2) or len(test_df) < 4:
        raise ValueError(
            f"Chronological split produced too few training ({len(train_df)}) or test ({len(test_df)}) "
            f"months for the {horizon_months}M horizon. Please widen the lookback window."
        )

    # 1. Evaluation model fitted strictly on Train split
    eval_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    eval_model.fit(train_df[feature_names], train_df["Actual_Bucket"])

    train_pred = eval_model.predict(train_df[feature_names])
    test_pred = eval_model.predict(test_df[feature_names])
    train_probs = eval_model.predict_proba(train_df[feature_names])
    test_probs = eval_model.predict_proba(test_df[feature_names])

    def _prob_df(prob_mat: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame(0.0, index=range(len(prob_mat)), columns=[f"Prob_{b}" for b in RETURN_BUCKETS])
        for col_i, cls_v in enumerate(classes):
            out[f"Prob_{int(cls_v)}"] = prob_mat[:, col_i]
        return out

    eval_classes = eval_model.classes_
    tr_p_df = _prob_df(train_probs, eval_classes)
    te_p_df = _prob_df(test_probs, eval_classes)

    train_out = train_df[["Date", "Target_End_Date", "Actual_Return", "Actual_Bucket"]].reset_index(drop=True)
    train_out["Split"] = "Train"
    train_out["Pred_Bucket"] = train_pred.astype(int)
    train_out = pd.concat([train_out, tr_p_df], axis=1)

    test_out = test_df[["Date", "Target_End_Date", "Actual_Return", "Actual_Bucket"]].reset_index(drop=True)
    test_out["Split"] = "Test (OOS)"
    test_out["Pred_Bucket"] = test_pred.astype(int)
    test_out = pd.concat([test_out, te_p_df], axis=1)

    predictions_df = pd.concat([train_out, test_out], ignore_index=True)
    predictions_df["Expected_Bucket_Return_Pct"] = sum(
        b * predictions_df[f"Prob_{b}"] for b in RETURN_BUCKETS
    )
    predictions_df["Exact_Match"] = predictions_df["Pred_Bucket"] == predictions_df["Actual_Bucket"]
    predictions_df["Within_1_Bucket"] = (
        np.abs(predictions_df["Pred_Bucket"] - predictions_df["Actual_Bucket"]) <= 3
    )

    # Metrics on OOS Test split
    y_true = test_out["Actual_Bucket"].values
    y_pred = test_out["Pred_Bucket"].values
    train_acc = float(accuracy_score(train_out["Actual_Bucket"].values, train_out["Pred_Bucket"].values))
    test_acc = float(accuracy_score(y_true, y_pred))

    # Safe balanced accuracy (computed over classes present in y_true)
    present_true = np.unique(y_true)
    recalls = [
        float(np.mean(y_pred[y_true == c] == c))
        for c in present_true
        if np.any(y_true == c)
    ]
    test_bal_acc = float(np.mean(recalls)) if recalls else float(balanced_accuracy_score(y_true, y_pred))
    test_within_1 = float(np.mean(np.abs(y_pred - y_true) <= 3))
    test_mae_pct = float(np.mean(np.abs(y_pred - test_out["Actual_Return"].values * 100.0)))

    # Directional hit rate: non-negative actual return (>=0) vs non-negative predicted bucket (>=0)
    actual_up = test_out["Actual_Return"].values >= 0.0
    test_exp_ret = predictions_df.loc[predictions_df["Split"] == "Test (OOS)", "Expected_Bucket_Return_Pct"].values
    pred_up = test_exp_ret >= 0.0
    test_dir_acc = float(np.mean(actual_up == pred_up))

    cm = confusion_matrix(y_true, y_pred, labels=RETURN_BUCKETS)
    bucket_cols = [BUCKET_SHORT_LABELS[b] for b in RETURN_BUCKETS]
    confusion_df = pd.DataFrame(cm, index=bucket_cols, columns=bucket_cols)
    confusion_df.index.name = "Actual Bucket"
    confusion_df.columns.name = "Predicted Bucket"

    # 2. Full Lookback Model (all settled observations inside [start_dt, end_dt]) for Live Forecast as of end_dt
    full_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    full_model.fit(labeled[feature_names], labeled["Actual_Bucket"])

    # Latest valid feature observation on or before lookback_end
    valid_feat_rows = work.dropna(subset=feature_names)
    valid_feat_rows = valid_feat_rows[valid_feat_rows["Date"] <= end_dt]
    if valid_feat_rows.empty:
        raise ValueError("No valid feature observation exists on or before Lookback End Date.")

    latest_row = valid_feat_rows.iloc[-1:]
    latest_asof_date = pd.Timestamp(latest_row["Date"].iloc[0])
    latest_x = latest_row[feature_names]

    raw_probs = full_model.predict_proba(latest_x)[0]
    latest_class_probs: Dict[int, float] = {b: 0.0 for b in RETURN_BUCKETS}
    for cls_val, p in zip(full_model.classes_, raw_probs):
        latest_class_probs[int(cls_val)] = float(p)

    latest_pred_bucket = int(full_model.predict(latest_x)[0])
    latest_confidence = float(latest_class_probs[latest_pred_bucket])
    latest_expected_return_pct = float(sum(b * p for b, p in latest_class_probs.items()))
    latest_feature_values = {f: float(latest_x[f].iloc[0]) for f in feature_names}

    active_node_ids, decision_path = _trace_decision_path(full_model, latest_x, feature_names)

    # Check if actual post-lookback forward return already exists in dataset (historical backtest check)
    post_ret_raw = latest_row["Actual_Return"].iloc[0]
    if pd.notna(post_ret_raw):
        post_actual_ret: Optional[float] = float(post_ret_raw)
        post_actual_bucket: Optional[int] = int(assign_return_bucket(pd.Series([post_actual_ret])).iloc[0])
    else:
        post_actual_ret = None
        post_actual_bucket = None

    # Feature importance from full lookback model
    fi_df = (
        pd.DataFrame(
            {
                "Feature_Code": feature_names,
                "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_names],
                "Factor_Group": [FEATURE_TO_GROUP.get(f, "Other") for f in feature_names],
                "Importance": full_model.feature_importances_.astype(float),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    grp_imp_df = (
        fi_df.groupby("Factor_Group", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    pretty_names = [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_names]
    rules_txt = export_text(full_model, feature_names=pretty_names, decimals=4)
    tree_nodes_df = _extract_tree_nodes(full_model, feature_names, active_node_ids=active_node_ids)

    return DecisionTreeHorizonResult(
        horizon_months=horizon_months,
        target_name=target_name,
        lookback_start=start_dt,
        lookback_end=end_dt,
        effective_start=pd.Timestamp(labeled["Date"].min()),
        effective_end=pd.Timestamp(labeled["Target_End_Date"].max()),
        feature_names=feature_names,
        eval_model=eval_model,
        full_model=full_model,
        train_start=pd.Timestamp(train_df["Date"].min()),
        train_end=pd.Timestamp(train_df["Date"].max()),
        test_start=pd.Timestamp(test_df["Date"].min()),
        test_end=pd.Timestamp(test_df["Date"].max()),
        n_train=len(train_df),
        n_test=len(test_df),
        n_purged=n_purged,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        test_balanced_accuracy=test_bal_acc,
        test_within_one_bucket_acc=test_within_1,
        test_directional_acc=test_dir_acc,
        test_mae_pct=test_mae_pct,
        predictions_df=predictions_df,
        confusion_df=confusion_df,
        feature_importance_df=fi_df,
        group_importance_df=grp_imp_df,
        latest_asof_date=latest_asof_date,
        latest_pred_bucket=latest_pred_bucket,
        latest_expected_return_pct=latest_expected_return_pct,
        latest_confidence=latest_confidence,
        latest_class_probs=latest_class_probs,
        latest_feature_values=latest_feature_values,
        latest_decision_path=decision_path,
        latest_active_node_ids=active_node_ids,
        post_lookback_actual_return=post_actual_ret,
        post_lookback_actual_bucket=post_actual_bucket,
        tree_rules_text=rules_txt,
        tree_nodes_df=tree_nodes_df,
    )


def run_decision_tree_suite(
    monthly_dataset: MonthlyFactorDataset,
    target_name: str,
    lookback_start: Union[str, pd.Timestamp],
    lookback_end: Union[str, pd.Timestamp],
    selected_groups: Optional[List[str]] = None,
    max_depth: int = 4,
    min_samples_leaf: int = 6,
    train_ratio: float = 0.75,
    class_weight: Optional[str] = None,
    random_state: int = 42,
    horizons: List[int] = PREDICTION_HORIZONS,
) -> DecisionTreeSuiteResult:
    """Run Decision Tree return-bucket classification across 1M, 3M, and 6M horizons."""
    groups = selected_groups if selected_groups else list(FACTOR_GROUPS.keys())
    results: Dict[int, DecisionTreeHorizonResult] = {}
    summary_rows: List[Dict[str, Any]] = []

    for h in horizons:
        res = run_decision_tree_for_horizon(
            monthly_dataset=monthly_dataset,
            target_name=target_name,
            horizon_months=h,
            lookback_start=lookback_start,
            lookback_end=lookback_end,
            selected_groups=groups,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            train_ratio=train_ratio,
            class_weight=class_weight,
            random_state=random_state,
        )
        results[h] = res
        top_feat = res.feature_importance_df.iloc[0]["Feature"] if not res.feature_importance_df.empty else "—"
        summary_rows.append(
            {
                "Horizon": f"{h}-Month",
                "Horizon_Months": h,
                "As-Of Date": res.latest_asof_date.strftime("%Y-%m-%d"),
                "Predicted Bucket": BUCKET_SHORT_LABELS[res.latest_pred_bucket],
                "Predicted_Bucket_Int": res.latest_pred_bucket,
                "Expected Return (Prob-Wt)": res.latest_expected_return_pct / 100.0,
                "Top Bucket Confidence": res.latest_confidence,
                "OOS Exact Accuracy": res.test_accuracy,
                "OOS Within ±1 Bucket": res.test_within_one_bucket_acc,
                "OOS Directional Hit Rate": res.test_directional_acc,
                "OOS Balanced Accuracy": res.test_balanced_accuracy,
                "OOS MAE (vs Actual)": res.test_mae_pct / 100.0,
                "Train / Test Months": f"{res.n_train} / {res.n_test}",
                "Top Driving Factor": top_feat,
                "Realized Post-Lookback": (
                    f"{res.post_lookback_actual_return:+.2%} ({BUCKET_SHORT_LABELS[res.post_lookback_actual_bucket]})"
                    if res.post_lookback_actual_return is not None and res.post_lookback_actual_bucket is not None
                    else "Live Forecast (Pending)"
                ),
            }
        )

    return DecisionTreeSuiteResult(
        target_name=target_name,
        lookback_start=pd.Timestamp(lookback_start),
        lookback_end=pd.Timestamp(lookback_end),
        selected_groups=groups,
        results_by_horizon=results,
        horizon_summary_df=pd.DataFrame(summary_rows),
    )



# ---------------------------------------------------------------------------
# Medallion Architecture Excel Export Engine (Bronze / Silver / Gold)
# ---------------------------------------------------------------------------
MEDALLION_LAYER_STYLES: Dict[str, Dict[str, str]] = {
    "Bronze": {
        "tab_color": "B45309",
        "header_fill": "7C2D12",
        "zebra_fill": "FFF7ED",
    },
    "Silver": {
        "tab_color": "64748B",
        "header_fill": "334155",
        "zebra_fill": "F8FAFC",
    },
    "Gold": {
        "tab_color": "CA8A04",
        "header_fill": "713F12",
        "zebra_fill": "FEFCE8",
    },
}


def _to_excel_bytes(source: Union[str, Path, BinaryIO]) -> bytes:
    """Read an Excel source (path or uploaded stream) into reusable raw bytes."""
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):
        return source.getvalue()
    pos = source.tell() if hasattr(source, "tell") else None
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if pos is not None and hasattr(source, "seek"):
        source.seek(pos)
    return data


def _make_medallion_sheet_name(
    layer: str,
    table_name: str,
    existing_names: set[str],
) -> str:
    """Construct a valid <=31-character Excel tab name formatted as `<Layer> - <Table Name>`."""
    invalid_chars = r'[]:*?/\\'
    clean_table = "".join(" " if ch in invalid_chars else ch for ch in str(table_name)).strip()
    prefix = f"{layer} - "
    max_table_len = 31 - len(prefix)
    base = f"{prefix}{clean_table[:max_table_len].rstrip()}"

    candidate = base
    suffix = 2
    while candidate in existing_names:
        tag = f" {suffix}"
        candidate = f"{base[:31 - len(tag)].rstrip()}{tag}"
        suffix += 1
    existing_names.add(candidate)
    return candidate


def _infer_excel_number_format(
    col_name: str,
    series: pd.Series,
    table_name: str,
    layer: str,
) -> Optional[str]:
    """Infer an appropriate Excel number format string for a DataFrame column."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return "yyyy-mm-dd"
    if pd.api.types.is_bool_dtype(series):
        return None
    if not pd.api.types.is_numeric_dtype(series):
        return None

    c_low = str(col_name).lower()
    t_low = str(table_name).lower()

    # Prices & Wealth Curves -> currency
    if "prices" in t_low or "wealth" in t_low or "($100)" in c_low:
        return "$#,##0.00"

    # Explicit integer / count / discrete bucket columns
    int_keywords = (
        "count", "months", "year_int", "node_id", "parent_id", "depth",
        "n_samples", "rows", "columns", "bucket", "horizon_months",
    )
    if (
        "confusion" in t_low
        or any(k in c_low for k in int_keywords)
        or (pd.api.types.is_integer_dtype(series) and "year" not in c_low)
    ):
        return "#,##0"
    if c_low == "year":
        return "0"

    # Rates / FX spot / Ratios / Z-scores / Correlations / Tree coordinates
    if "usdcad_rate" in c_low:
        return "0.0000"
    if any(
        k in c_low
        for k in (
            "sharpe", "sortino", "calmar", "info ratio", "corr", "beta",
            "zscore", "impurity", "threshold", "expected_bucket_return_pct",
            "expected_return_pct",
        )
    ) or c_low in ("x", "y"):
        return "0.00"
    if "corr" in t_low:
        return "0.00"

    # Percentage-like financial & ML metric columns
    pct_keywords = (
        "return", "cagr", "vol", "drawdown", "alpha", "capture", "pct",
        "rate", "weight", "contrib", "risk", "drag", "fx", "mom", "spread",
        "prob_", "accuracy", "confidence", "hit", "mae", "importance",
        "exposure", "tracking error", "arithmetic mean", "downside dev",
        "local", "cad", "funding", "mix ", "70/30", "government bond",
        "public equities", "commodity", "alternatives", "real estate",
        "xgb.to", "acwi", "dbc", "igf", "psp", "qai", "rwo", "alt_ew",
        "dom_conf",
    )
    if any(k in c_low for k in pct_keywords) or (
        layer == "Bronze" and any(k in t_low for k in ("etf mo", "etf yr", "asset mix", "ref & funding"))
    ):
        return "0.00%"

    return "0.00"


def _clean_cell_value(val: Any) -> Any:
    """Convert pandas/numpy values into openpyxl-safe native Python scalars."""
    if val is None:
        return None
    if isinstance(val, (pd.Timestamp,)):
        return val.to_pydatetime()
    if isinstance(val, (np.floating, float)):
        if np.isnan(val) or np.isinf(val):
            return None
        return float(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, str):
        # Strip simple HTML formatting tags used in Plotly annotations
        cleaned = val.replace("<br>", " | ").replace("<b>", "").replace("</b>", "")
        return cleaned
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _write_styled_sheet(
    wb: Any,
    sheet_name: str,
    df: pd.DataFrame,
    layer: str,
    table_name: str,
) -> None:
    """Write a DataFrame to an openpyxl worksheet with professional medallion styling."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    style = MEDALLION_LAYER_STYLES.get(layer, MEDALLION_LAYER_STYLES["Silver"])
    ws = wb.create_sheet(title=sheet_name)
    ws.sheet_properties.tabColor = style["tab_color"]

    header_fill = PatternFill(start_color=style["header_fill"], end_color=style["header_fill"], fill_type="solid")
    zebra_fill = PatternFill(start_color=style["zebra_fill"], end_color=style["zebra_fill"], fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="0F172A")
    thin_side = Side(border_style="thin", color="E2E8F0")
    header_bottom = Side(border_style="medium", color=style["tab_color"])
    body_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    header_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=header_bottom)
    align_header = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_right = Alignment(horizontal="right", vertical="center")
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")

    cols = [str(c) for c in df.columns]
    col_formats = [
        _infer_excel_number_format(c, df.iloc[:, i], table_name=table_name, layer=layer)
        for i, c in enumerate(cols)
    ]

    # Header row
    ws.row_dimensions[1].height = 24
    max_widths = [len(c) for c in cols]
    for c_idx, col_label in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=col_label)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = header_border
        cell.alignment = align_header

    # Data rows
    for r_idx, row_vals in enumerate(df.itertuples(index=False, name=None), start=2):
        is_zebra = (r_idx % 2 == 1)
        for c_idx, raw_val in enumerate(row_vals, start=1):
            val = _clean_cell_value(raw_val)
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = body_font
            cell.border = body_border
            if is_zebra:
                cell.fill = zebra_fill

            num_fmt = col_formats[c_idx - 1]
            if num_fmt and val is not None:
                cell.number_format = num_fmt

            if isinstance(val, (int, float)):
                cell.alignment = align_right
            elif isinstance(val, (pd.Timestamp,)) or hasattr(val, "strftime"):
                cell.alignment = align_center
            else:
                cell.alignment = align_left

            disp_len = len(str(val)) if val is not None else 0
            if hasattr(val, "strftime"):
                disp_len = 12
            elif isinstance(val, float):
                disp_len = 11
            if disp_len > max_widths[c_idx - 1]:
                max_widths[c_idx - 1] = disp_len

    # Freeze header, enable auto-filter, and fit column widths
    ws.freeze_panes = "A2"
    if len(cols) > 0:
        last_col_letter = get_column_letter(len(cols))
        last_row = max(1, len(df) + 1)
        ws.auto_filter.ref = f"A1:{last_col_letter}{last_row}"
        for c_idx, width in enumerate(max_widths, start=1):
            ws.column_dimensions[get_column_letter(c_idx)].width = min(42, max(11, width + 4))


def collect_medallion_tables(
    case_study_source: Union[str, Path, BinaryIO] = "Case Study.xlsx",
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = False,
    prorate_ytd_funding: bool = False,
    p2_target_name: str = "Mix 1",
    p2_lookback_start: Union[str, pd.Timestamp] = "2010-01-31",
    p2_lookback_end: Union[str, pd.Timestamp] = "2026-09-30",
    p2_selected_groups: Optional[List[str]] = None,
    p2_max_depth: int = 4,
    p2_min_samples_leaf: int = 6,
    p2_train_ratio: float = 0.75,
    p2_class_weight: Optional[str] = None,
) -> Tuple[List[Tuple[str, str, str, pd.DataFrame]], Dict[str, Any]]:
    """Assemble all Bronze (raw), Silver (cleaned/feature), and Gold (analytics/ML) tables."""
    import io

    case_bytes = _to_excel_bytes(case_study_source)
    etf_bytes = _to_excel_bytes(etf_returns_source)

    tables: List[Tuple[str, str, str, pd.DataFrame]] = []

    # =======================================================================
    # 1. BRONZE LAYER — Raw Source Sheets (Exact Ingested Fidelity)
    # =======================================================================
    bronze_case_map = [
        ("Asset Mix", "Asset Mix", "Raw Asset Mix allocation sheet from Case Study.xlsx"),
        ("Reference Index and Funding", "Ref & Funding", "Raw Reference Index and Funding rate sheet from Case Study.xlsx"),
    ]
    case_xls = pd.ExcelFile(io.BytesIO(case_bytes))
    for sheet_in, tbl_name, desc in bronze_case_map:
        if sheet_in in case_xls.sheet_names:
            raw_df = case_xls.parse(sheet_name=sheet_in)
            tables.append(("Bronze", tbl_name, desc, raw_df))

    bronze_etf_map = [
        ("Monthly_Returns_CAD", "ETF Mo CAD", "Raw monthly CAD total returns for underlying ETFs"),
        ("Yearly_Returns_CAD", "ETF Yr CAD", "Raw yearly CAD total returns & USD/CAD FX return"),
        ("Monthly_Returns_Local", "ETF Mo Local", "Raw monthly Local-currency total returns for underlying ETFs"),
        ("Yearly_Returns_Local", "ETF Yr Local", "Raw yearly Local-currency total returns for underlying ETFs"),
        ("Monthly_Prices_CAD", "ETF Prices CAD", "Raw monthly CAD total-return price series for ETFs"),
        ("Monthly_FX_USDCAD", "FX USDCAD", "Raw monthly USD/CAD spot rates and FX returns"),
        ("Summary_and_Data_Quality", "Data Quality", "Raw ETF coverage and data quality summary table"),
    ]
    etf_xls = pd.ExcelFile(io.BytesIO(etf_bytes))
    for sheet_in, tbl_name, desc in bronze_etf_map:
        if sheet_in in etf_xls.sheet_names:
            raw_df = etf_xls.parse(sheet_name=sheet_in)
            tables.append(("Bronze", tbl_name, desc, raw_df))

    # =======================================================================
    # 2. SILVER LAYER — Cleaned, Aligned & Feature-Engineered Datasets
    # =======================================================================
    p1_ds = load_and_prepare_data(
        case_study_source=io.BytesIO(case_bytes),
        etf_returns_source=io.BytesIO(etf_bytes),
        include_ytd=include_ytd,
        prorate_ytd_funding=prorate_ytd_funding,
    )
    p1_wealth, p1_dd = compute_wealth_and_drawdowns(p1_ds.yearly_df, p1_ds.all_portfolios)
    p1_active = compute_active_returns(p1_ds.yearly_df, p1_ds.mix_names)
    p1_drag = compute_funding_drag(p1_ds.yearly_df, p1_ds.weights_df)
    p1_fx = compute_fx_contribution(
        p1_ds.yearly_df,
        p1_ds.weights_df,
        etf_returns_source=io.BytesIO(etf_bytes),
        include_ytd=include_ytd,
        n_years_cagr=p1_ds.n_years_cagr,
    )
    p1_vol = load_within_year_realized_vol(
        etf_returns_source=io.BytesIO(etf_bytes),
        include_ytd=include_ytd,
    )
    p1_reg = compute_economic_and_vol_regimes(p1_ds.yearly_df, p1_vol, p1_ds.all_portfolios)

    weights_clean = p1_ds.weights_df.copy()
    weights_clean["Gross Exposure"] = weights_clean.drop(columns=[FUNDING_COL], errors="ignore").sum(axis=1)
    weights_clean = weights_clean.reset_index()

    p2_mo = load_monthly_factor_dataset(
        case_study_source=io.BytesIO(case_bytes),
        etf_returns_source=io.BytesIO(etf_bytes),
    )

    effective_target = p2_target_name if p2_target_name in p2_mo.target_options else p2_mo.target_options[0]
    p2_fallback_note = ""
    try:
        p2_suite = run_decision_tree_suite(
            monthly_dataset=p2_mo,
            target_name=effective_target,
            lookback_start=p2_lookback_start,
            lookback_end=p2_lookback_end,
            selected_groups=p2_selected_groups,
            max_depth=p2_max_depth,
            min_samples_leaf=p2_min_samples_leaf,
            train_ratio=p2_train_ratio,
            class_weight=p2_class_weight,
        )
    except ValueError as err:
        p2_fallback_note = f"Fallback to full default lookback ({err})"
        p2_suite = run_decision_tree_suite(
            monthly_dataset=p2_mo,
            target_name=effective_target,
            lookback_start="2010-01-31",
            lookback_end=p2_mo.max_date,
            selected_groups=list(FACTOR_GROUPS.keys()),
            max_depth=4,
            min_samples_leaf=6,
            train_ratio=0.75,
            class_weight=None,
        )

    # Point-in-time ML feature matrix enriched with 1M / 3M / 6M forward returns & buckets
    ml_factors_df = build_factor_matrix(p2_mo.monthly_df, effective_target).copy()
    target_series = p2_mo.monthly_df[effective_target].astype(float)
    for h in PREDICTION_HORIZONS:
        fwd = _forward_cum_return(target_series, h)
        ml_factors_df[f"Fwd_{h}M_Return"] = fwd
        ml_factors_df[f"Fwd_{h}M_Bucket"] = np.where(fwd.notna(), assign_return_bucket(fwd.fillna(0.0)), np.nan)

    tables.extend(
        [
            ("Silver", "Mix Weights", "Cleaned portfolio allocation weights and gross exposure", weights_clean),
            ("Silver", "Yearly Returns", "Aligned yearly CAD returns, funding, RF proxy, mixes & 70/30 reference", p1_ds.yearly_df.copy()),
            ("Silver", "Wealth Curves", "Cumulative growth of $100 CAD (yearly rebalanced)", p1_wealth),
            ("Silver", "Drawdowns", "Yearly peak-to-trough drawdown series (%)", p1_dd),
            ("Silver", "Active Returns", "Annual active returns (Mix minus 70/30 Reference)", p1_active),
            ("Silver", "Funding Drag", "Explicit annual leverage funding cost drag & funding rate", p1_drag),
            ("Silver", "Yearly FX", "Yearly Local vs. CAD vs. FX return decomposition per mix", p1_fx.yearly_fx_df),
            ("Silver", "Regime Years", "Yearly returns enriched with Realized Vol, Economic Regime & Vol Regime", p1_reg.yearly_classified_df),
            ("Silver", "Monthly Returns", "Aligned monthly CAD/Local asset returns, FX, funding & monthly portfolio mixes", p2_mo.monthly_df.copy()),
            ("Silver", "ML Factors", f"Point-in-time FX, Momentum & Macro factors + 1M/3M/6M forward targets ({effective_target})", ml_factors_df),
        ]
    )

    # =======================================================================
    # 3. GOLD LAYER — Executive Analytics, KPIs & Decision Tree Outputs
    # =======================================================================
    p1_summary = compute_summary_metrics(p1_ds.yearly_df, p1_ds.all_portfolios, p1_ds.n_years_cagr).reset_index()
    p1_attrib = compute_attribution(p1_ds.yearly_df, p1_ds.weights_df)
    p1_asset_stats, p1_corr = compute_asset_class_stats(p1_ds.yearly_df, p1_ds.n_years_cagr)
    p1_asset_stats = p1_asset_stats.reset_index()
    p1_corr = p1_corr.reset_index().rename(columns={"index": "Asset Class"})
    p1_fx_summary = p1_fx.summary_df.reset_index()

    # Combine multi-horizon Decision Tree diagnostics cleanly with Horizon column
    fi_frames: List[pd.DataFrame] = []
    cm_frames: List[pd.DataFrame] = []
    node_frames: List[pd.DataFrame] = []
    for h in PREDICTION_HORIZONS:
        h_res = p2_suite.results_by_horizon[h]

        fi_part = h_res.feature_importance_df.copy()
        fi_part.insert(0, "Horizon", f"{h}-Month")
        fi_frames.append(fi_part)

        cm_part = h_res.confusion_df.reset_index().copy()
        cm_part.insert(0, "Horizon", f"{h}-Month")
        cm_frames.append(cm_part)

        node_part = h_res.tree_nodes_df.copy()
        node_part.insert(0, "Horizon", f"{h}-Month")
        node_frames.append(node_part)

    dt_feat_imp_all = pd.concat(fi_frames, ignore_index=True)
    dt_confusion_all = pd.concat(cm_frames, ignore_index=True)
    dt_nodes_all = pd.concat(node_frames, ignore_index=True)

    tables.extend(
        [
            ("Gold", "Perf Summary", "Page 1 complete historical performance, risk & benchmark metrics", p1_summary),
            ("Gold", "Attribution", "Return contribution and Euler risk contribution per mix & asset class", p1_attrib),
            ("Gold", "Asset Stats", "Underlying asset class risk-return summary statistics", p1_asset_stats),
            ("Gold", "Asset Corr", "Underlying asset class yearly return correlation matrix", p1_corr),
            ("Gold", "FX Summary", "Unhedged USD/CAD FX CAGR contribution & volatility impact summary", p1_fx_summary),
            ("Gold", "Econ Regimes", "4-Quadrant Economic Regime (Growth x Inflation) performance summary", p1_reg.econ_summary_df),
            ("Gold", "Vol Regimes", "High vs. Low Realized Volatility Regime performance summary", p1_reg.vol_summary_df),
            ("Gold", "DT Summary", f"Page 2 Decision Tree 1M/3M/6M forecast & OOS validation summary ({effective_target})", p2_suite.horizon_summary_df),
            ("Gold", "DT Preds 1M", f"Page 2 Decision Tree 1-Month historical predictions & probabilities ({effective_target})", p2_suite.results_by_horizon[1].predictions_df),
            ("Gold", "DT Preds 3M", f"Page 2 Decision Tree 3-Month historical predictions & probabilities ({effective_target})", p2_suite.results_by_horizon[3].predictions_df),
            ("Gold", "DT Preds 6M", f"Page 2 Decision Tree 6-Month historical predictions & probabilities ({effective_target})", p2_suite.results_by_horizon[6].predictions_df),
            ("Gold", "DT Feat Imp", f"Page 2 Decision Tree Gini feature importances across 1M, 3M & 6M ({effective_target})", dt_feat_imp_all),
            ("Gold", "DT Confusion", f"Page 2 Out-of-Sample 5x5 confusion matrices across 1M, 3M & 6M ({effective_target})", dt_confusion_all),
            ("Gold", "DT Tree Nodes", f"Page 2 Decision Tree split rules, leaf probabilities & active path ({effective_target})", dt_nodes_all),
        ]
    )

    meta = {
        "page1_window": "2009–2026 YTD (17.75 Yrs)" if include_ytd else "2009–2025 (17 Full Calendar Years)",
        "prorate_ytd_funding": prorate_ytd_funding,
        "page2_target": effective_target,
        "page2_lookback_start": p2_suite.lookback_start.strftime("%Y-%m-%d"),
        "page2_lookback_end": p2_suite.lookback_end.strftime("%Y-%m-%d"),
        "page2_factor_groups": ", ".join(p2_suite.selected_groups),
        "page2_max_depth": p2_max_depth,
        "page2_min_samples_leaf": p2_min_samples_leaf,
        "page2_train_ratio": p2_train_ratio,
        "page2_class_weight": p2_class_weight or "uniform",
        "page2_note": p2_fallback_note,
    }
    return tables, meta


def build_medallion_excel_bytes(
    case_study_source: Union[str, Path, BinaryIO] = "Case Study.xlsx",
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = False,
    prorate_ytd_funding: bool = False,
    p2_target_name: str = "Mix 1",
    p2_lookback_start: Union[str, pd.Timestamp] = "2010-01-31",
    p2_lookback_end: Union[str, pd.Timestamp] = "2026-09-30",
    p2_selected_groups: Optional[List[str]] = None,
    p2_max_depth: int = 4,
    p2_min_samples_leaf: int = 6,
    p2_train_ratio: float = 0.75,
    p2_class_weight: Optional[str] = None,
) -> bytes:
    """Build a single styled Medallion-architecture Excel workbook (Bronze, Silver, Gold) in memory."""
    import io
    import openpyxl

    tables, meta = collect_medallion_tables(
        case_study_source=case_study_source,
        etf_returns_source=etf_returns_source,
        include_ytd=include_ytd,
        prorate_ytd_funding=prorate_ytd_funding,
        p2_target_name=p2_target_name,
        p2_lookback_start=p2_lookback_start,
        p2_lookback_end=p2_lookback_end,
        p2_selected_groups=p2_selected_groups,
        p2_max_depth=p2_max_depth,
        p2_min_samples_leaf=p2_min_samples_leaf,
        p2_train_ratio=p2_train_ratio,
        p2_class_weight=p2_class_weight,
    )

    wb = openpyxl.Workbook()
    # Remove default blank sheet
    wb.remove(wb.active)

    used_names: set[str] = set()
    catalog_rows: List[Dict[str, Any]] = []
    sheet_specs: List[Tuple[str, str, str, str, pd.DataFrame]] = []

    for layer, tbl_name, desc, df in tables:
        sheet_name = _make_medallion_sheet_name(layer, tbl_name, used_names)
        sheet_specs.append((layer, sheet_name, tbl_name, desc, df))
        catalog_rows.append(
            {
                "Layer": layer,
                "Tab Name": sheet_name,
                "Table Name": tbl_name,
                "Rows": int(len(df)),
                "Columns": int(len(df.columns)),
                "Description": desc,
            }
        )

    # Reserve and append the Gold Data Catalog tab
    catalog_tab_name = _make_medallion_sheet_name("Gold", "Data Catalog", used_names)
    catalog_rows.append(
        {
            "Layer": "Gold",
            "Tab Name": catalog_tab_name,
            "Table Name": "Data Catalog",
            "Rows": len(catalog_rows) + 1,
            "Columns": 6,
            "Description": (
                f"Medallion inventory | P1 Window: {meta['page1_window']} | "
                f"P2 Target: {meta['page2_target']} ({meta['page2_lookback_start']} to {meta['page2_lookback_end']})"
            ),
        }
    )
    catalog_df = pd.DataFrame(catalog_rows)

    # Write all Bronze -> Silver -> Gold tables in medallion order
    for layer, sheet_name, tbl_name, _desc, df in sheet_specs:
        _write_styled_sheet(wb, sheet_name, df, layer=layer, table_name=tbl_name)

    _write_styled_sheet(wb, catalog_tab_name, catalog_df, layer="Gold", table_name="Data Catalog")

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def export_medallion_workbook(
    output_path: Union[str, Path] = "asset_mix_medallion_export.xlsx",
    **kwargs: Any,
) -> Path:
    """Write the complete Medallion-architecture Excel workbook to `output_path`."""
    out = Path(output_path)
    out.write_bytes(build_medallion_excel_bytes(**kwargs))
    return out


if __name__ == "__main__":
    ds = load_and_prepare_data(include_ytd=False)
    print("=== PAGE 1: PERFORMANCE & RISK SUMMARY (2009–2025, Yearly CAD) ===")
    summary = compute_summary_metrics(ds.yearly_df, ds.all_portfolios, ds.n_years_cagr)
    print(
        summary[
            ["CAGR", "Volatility", "Sharpe Ratio", "Sortino Ratio", "Max Yearly Drawdown", "Active CAGR", "Tracking Error"]
        ].to_string(float_format=lambda x: f"{x:.4f}")
    )

    print("\n=== PAGE 2: DECISION TREE BUCKET FORECASTS (1M / 3M / 6M, Lookback 2010-01-31 to 2026-09-30) ===")
    mo_ds = load_monthly_factor_dataset()
    for target in ["Mix 1", "Mix 2", "Mix 3", REFERENCE_PROXY_COL]:
        suite = run_decision_tree_suite(
            mo_ds,
            target_name=target,
            lookback_start="2010-01-31",
            lookback_end="2026-09-30",
        )
        print(f"\n--- {target} ---")
        cols = [
            "Horizon",
            "Predicted Bucket",
            "Expected Return (Prob-Wt)",
            "Top Bucket Confidence",
            "OOS Exact Accuracy",
            "OOS Within ±1 Bucket",
            "OOS Directional Hit Rate",
            "Top Driving Factor",
        ]
        print(suite.horizon_summary_df[cols].to_string(index=False))
