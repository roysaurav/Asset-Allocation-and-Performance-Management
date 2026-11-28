"""Hybrid Yearly/Monthly Portfolio Analytics, Forward Simulator & ML Signal Engine (CAD).

Reads `Case Study.xlsx` and `etf_monthly_and_yearly_total_returns.xlsx` to power
a strictly 3-page Streamlit dashboard:

- Page 1 (YEARLY DATA): Historical Performance, Risk & Mix Profiles vs. 70/30 Reference
  using `Yearly_Returns_CAD` and `Reference Index and Funding`.
- Page 2 (MONTHLY DATA): Future Potential Gain/Loss Range Simulator using
  `Monthly_Returns_CAD` (monthly-step Fat-Tailed Student-t Monte Carlo, 3-Month Block
  Bootstrap, and Gaussian Monte Carlo — including intra-horizon monthly Max Drawdown).
- Page 3 (MONTHLY DATA): Machine Learning Pattern & Signal Detection (`scikit-learn`)
  using `Monthly_Returns_CAD` (GMM Macro Regimes, Isolation Forest Tail Anomalies,
  Random Forest Active-Return Drivers, and PCA Latent Risk Factors).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


ASSET_TO_ETF_MAP: Dict[str, str] = {
    "Government Bond": "XGB.TO",
    "Public Equities": "ACWI",
    "Commodity": "DBC",
    "Alternatives": "ALT_EW_CAD",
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
REFERENCE_COL: str = "70/30 Reference"
REFERENCE_PROXY_COL: str = "70/30 Reference (Monthly Proxy)"
FUNDING_COL: str = "Cash and Funding"
RF_COL: str = "Risk-Free Proxy"
FUNDING_SPREAD_BPS: float = 0.0030  # Funding rate quoted at +30 bps over cash/Rf

REGIME_ORDER: List[str] = [
    "Low-Rate / Bond-Diversified",
    "Reflationary / Low-Vol Boom",
    "Higher-Rate / Positive Corr",
]


@dataclass
class PortfolioDataset:
    """Container holding parsed yearly inputs and computed yearly portfolio returns (Page 1)."""

    weights_df: pd.DataFrame
    yearly_df: pd.DataFrame
    mix_names: List[str]
    all_portfolios: List[str]
    include_ytd: bool
    prorate_ytd_funding: bool
    n_years_cagr: float


@dataclass
class MonthlyPortfolioDataset:
    """Container holding monthly CAD ETF returns, mix returns & rolling macro features (Pages 2 & 3)."""

    weights_df: pd.DataFrame
    monthly_df: pd.DataFrame
    mix_names: List[str]
    all_portfolios: List[str]
    include_ytd: bool
    n_months: int


@dataclass
class MonthlySimulationOutput:
    """Container for monthly-step forward gain/loss simulation outputs (Page 2)."""

    summary_df: pd.DataFrame
    terminal_returns: Dict[str, np.ndarray]
    terminal_active: Dict[str, np.ndarray]
    max_drawdowns: Dict[str, np.ndarray]
    fan_df: pd.DataFrame
    horizon_years: int
    horizon_months: int
    n_sims: int
    method: str
    funding_rate: float
    calibration_months: int


@dataclass
class MLRegimeOutput:
    """Container for monthly GMM macro regime clustering outputs (Page 3)."""

    timeline_df: pd.DataFrame
    conditional_perf_df: pd.DataFrame
    centroids_df: pd.DataFrame
    transition_matrix: pd.DataFrame
    latest_regime: str
    latest_confidence: float
    latest_date: pd.Timestamp


@dataclass
class MLAnomalyOutput:
    """Container for monthly Isolation Forest anomaly detection outputs (Page 3)."""

    timeline_df: pd.DataFrame
    top_anomalies_df: pd.DataFrame
    n_flagged: int
    latest_date: pd.Timestamp
    latest_score: float
    latest_flagged: bool


@dataclass
class MLDriverOutput:
    """Container for monthly Random Forest active-return drivers and live macro signals (Page 3)."""

    importance_df: pd.DataFrame
    r2_scores: Dict[str, float]
    live_signals_df: pd.DataFrame
    latest_date: pd.Timestamp


@dataclass
class MLPCAOutput:
    """Container for sign-aligned monthly PCA latent factor discovery (Page 3)."""

    explained_variance: pd.Series
    asset_loadings_df: pd.DataFrame
    portfolio_exposures_df: pd.DataFrame


# ---------------------------------------------------------------------------
# 1. PAGE 1 ENGINE (YEARLY DATA): Historical Performance, Risk & Mix Profiles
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
    """Load Excel sheets, align yearly CAD returns, and compute mix returns (Page 1)."""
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


# ---------------------------------------------------------------------------
# 2. MONTHLY DATA LOADER (SHARED BY PAGES 2 & 3)
# ---------------------------------------------------------------------------
def load_monthly_portfolio_data(
    case_study_source: Union[str, Path, BinaryIO] = "Case Study.xlsx",
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = True,
) -> MonthlyPortfolioDataset:
    """Load monthly CAD returns, compute portfolio mixes & engineer rolling macro features.

    Parameters
    ----------
    include_ytd : bool, default True
        If True, includes all 213 months (Jan 2009–Sep 2026).
        If False, restricts to the 204 full-year months (Jan 2009–Dec 2025).
    """
    weights_df = load_asset_mix_weights(case_study_source)
    ref_yr = pd.read_excel(case_study_source, sheet_name="Reference Index and Funding")
    ref_yr["Year_Int"] = ref_yr["Year"].astype(str).str.extract(r"(\d{4})")[0].astype(int)
    fund_map = dict(zip(ref_yr["Year_Int"], ref_yr["Funding rate (+30bp)"].astype(float)))

    mo = pd.read_excel(etf_returns_source, sheet_name="Monthly_Returns_CAD")
    mo["Date"] = pd.to_datetime(mo["Date"])
    mo["Year_Int"] = mo["Date"].dt.year

    if not include_ytd:
        mo = mo.loc[mo["Year_Int"] <= 2025].reset_index(drop=True)

    mo["Funding_Ann"] = mo["Year_Int"].map(fund_map)
    mo[FUNDING_COL] = mo["Funding_Ann"] / 12.0

    for asset, ticker in ASSET_TO_ETF_MAP.items():
        mo[asset] = mo[ticker].astype(float)

    mix_names = weights_df.index.tolist()
    for mix in mix_names:
        w = weights_df.loc[mix]
        mo[mix] = sum(mo[asset] * float(w[asset]) for asset in weights_df.columns)

    # Monthly 70/30 Reference Proxy = 70% Global Equity (ACWI) + 30% Gov Bond (XGB.TO)
    mo[REFERENCE_PROXY_COL] = 0.70 * mo["Public Equities"] + 0.30 * mo["Government Bond"]

    # Merge USD/CAD FX monthly returns for FX factors
    fx_df = pd.read_excel(etf_returns_source, sheet_name="Monthly_FX_USDCAD")
    fx_df["Date"] = pd.to_datetime(fx_df["Date"])
    mo = mo.merge(fx_df[["Date", "USDCAD_Rate", "USDCAD_Monthly_Return"]], on="Date", how="left")

    # Rolling FX, Momentum, Macro & Regime features (Pages 2 & 3)
    mo["FX_Mom_3M"] = (1.0 + mo["USDCAD_Monthly_Return"]).rolling(3).apply(np.prod, raw=True) - 1.0
    mo["FX_Mom_12M"] = (1.0 + mo["USDCAD_Monthly_Return"]).rolling(12).apply(np.prod, raw=True) - 1.0
    mo["FX_Vol_6M"] = mo["USDCAD_Monthly_Return"].rolling(6).std() * np.sqrt(12.0)
    mo["Eq_Mom_3M"] = (1.0 + mo["Public Equities"]).rolling(3).apply(np.prod, raw=True) - 1.0
    mo["Eq_Mom_12M"] = (1.0 + mo["Public Equities"]).rolling(12).apply(np.prod, raw=True) - 1.0
    mo["Bond_Mom_12M"] = (1.0 + mo["Government Bond"]).rolling(12).apply(np.prod, raw=True) - 1.0
    mo["Comm_Mom_12M"] = (1.0 + mo["Commodity"]).rolling(12).apply(np.prod, raw=True) - 1.0
    mo["Alt_Mom_12M"] = (1.0 + mo["Alternatives"]).rolling(12).apply(np.prod, raw=True) - 1.0
    mo["RE_Mom_12M"] = (1.0 + mo["Real Estate"]).rolling(12).apply(np.prod, raw=True) - 1.0
    mo["Eq_Vol_6M"] = mo["Public Equities"].rolling(6).std() * np.sqrt(12.0)
    mo["Eq_Bond_Corr_12M"] = mo["Public Equities"].rolling(12).corr(mo["Government Bond"])
    mo["Funding_Rate"] = mo["Funding_Ann"]
    mo["Cross_Asset_Disp"] = mo[INVESTABLE_ASSETS].std(axis=1)

    # Monthly regime indicators (6M Growth, 6M Inflation, 6M 70/30 Realized Vol)
    mo["Growth_6M"] = (1.0 + mo["Public Equities"]).rolling(6).apply(np.prod, raw=True) - 1.0
    mo["Infl_6M"] = (1.0 + mo["Commodity"]).rolling(6).apply(np.prod, raw=True) - 1.0
    mo["Vol7030_6M"] = mo[REFERENCE_PROXY_COL].rolling(6).std() * np.sqrt(12.0)

    for mix in mix_names:
        r12_m = (1.0 + mo[mix]).rolling(12).apply(np.prod, raw=True) - 1.0
        r12_ref = (1.0 + mo[REFERENCE_PROXY_COL]).rolling(12).apply(np.prod, raw=True) - 1.0
        mo[f"{mix}_Act12M"] = r12_m - r12_ref

    return MonthlyPortfolioDataset(
        weights_df=weights_df,
        monthly_df=mo,
        mix_names=mix_names,
        all_portfolios=mix_names + [REFERENCE_PROXY_COL],
        include_ytd=include_ytd,
        n_months=len(mo),
    )


# ---------------------------------------------------------------------------
# 3. PAGE 2 ENGINE (MONTHLY DATA): Future Potential Gain/Loss Range Simulator
# ---------------------------------------------------------------------------
def run_monthly_forward_simulation(
    monthly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    horizon_years: int = 5,
    n_sims: int = 10000,
    method: str = "student_t",
    funding_rate: float = 0.0303,
    vol_multiplier: float = 1.0,
    block_size: int = 3,
    seed: int = 42,
) -> MonthlySimulationOutput:
    """Simulate future monthly-step total returns, active spreads & intra-horizon Max DD.

    Parameters
    ----------
    method : {'student_t', 'block_bootstrap', 'monte_carlo'}
        - 'student_t': Correlated monthly multivariate Student-t (df=6) capturing fat tails.
        - 'block_bootstrap': Contiguous monthly block resampling (preserves vol clustering).
        - 'monte_carlo': Correlated monthly multivariate Gaussian.
    funding_rate : float
        Assumed forward annual CAD funding rate (applied monthly as funding_rate / 12).
    vol_multiplier : float
        Covariance/dispersion stress multiplier (1.0 = historical monthly baseline).
    """
    rng = np.random.default_rng(seed)
    n_months = int(horizon_years * 12)
    hist = monthly_df[INVESTABLE_ASSETS].values  # shape (T, 5)
    T = len(hist)

    if method in ("student_t", "monte_carlo"):
        mu = hist.mean(axis=0)
        cov = np.cov(hist, rowvar=False, ddof=1) * (vol_multiplier ** 2)
        if method == "student_t":
            df_t = 6.0
            cov_scale = cov * (df_t - 2.0) / df_t
            z = rng.multivariate_normal(np.zeros(len(INVESTABLE_ASSETS)), cov_scale, size=(n_sims, n_months))
            chi2 = rng.chisquare(df_t, size=(n_sims, n_months, 1))
            draws = mu + z / np.sqrt(chi2 / df_t)
        else:
            draws = rng.multivariate_normal(mu, cov, size=(n_sims, n_months))
    elif method == "block_bootstrap":
        hist_adj = hist.copy()
        if vol_multiplier != 1.0:
            mean_vec = hist_adj.mean(axis=0, keepdims=True)
            hist_adj = mean_vec + (hist_adj - mean_vec) * vol_multiplier
        b_len = max(1, min(int(block_size), T - 1))
        n_blocks = int(np.ceil(n_months / b_len))
        starts = rng.integers(0, T - b_len + 1, size=(n_sims, n_blocks))
        offsets = np.arange(b_len)[None, None, :]
        idx = (starts[:, :, None] + offsets).reshape(n_sims, n_blocks * b_len)[:, :n_months]
        draws = hist_adj[idx]
    else:
        raise ValueError(f"Unsupported monthly simulation method: {method}")

    # Monthly 70/30 Reference Proxy = 30% Gov Bond (idx 0) + 70% Public Equities (idx 1)
    w_ref = np.array([0.30, 0.70, 0.0, 0.0, 0.0])
    ref_m = np.clip(np.tensordot(draws, w_ref, axes=([2], [0])), -0.95, None)
    ref_paths = np.concatenate([np.ones((n_sims, 1)), np.cumprod(1.0 + ref_m, axis=1)], axis=1)
    ref_cum = ref_paths[:, -1] - 1.0

    fund_m = funding_rate / 12.0
    terminal_returns: Dict[str, np.ndarray] = {}
    terminal_active: Dict[str, np.ndarray] = {}
    max_drawdowns: Dict[str, np.ndarray] = {}
    fan_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    all_ports = weights_df.index.tolist() + [REFERENCE_PROXY_COL]

    for p in all_ports:
        if p == REFERENCE_PROXY_COL:
            paths = ref_paths
            cum_ret = ref_cum
            active_cum = np.zeros(n_sims)
        else:
            w_a = weights_df.loc[p, INVESTABLE_ASSETS].values.astype(float)
            w_f = float(weights_df.loc[p, FUNDING_COL])
            p_m = np.clip(np.tensordot(draws, w_a, axes=([2], [0])) + w_f * fund_m, -0.95, None)
            paths = np.concatenate([np.ones((n_sims, 1)), np.cumprod(1.0 + p_m, axis=1)], axis=1)
            cum_ret = paths[:, -1] - 1.0
            active_cum = cum_ret - ref_cum

        run_max = np.maximum.accumulate(paths, axis=1)
        mdd_paths = (paths / run_max - 1.0).min(axis=1)

        terminal_returns[p] = cum_ret
        terminal_active[p] = active_cum
        max_drawdowns[p] = mdd_paths

        # Monthly wealth fan cone ($100 initial investment)
        for mo_idx in range(n_months + 1):
            w_mo = 100.0 * paths[:, mo_idx]
            fan_rows.append(
                {
                    "Portfolio": p,
                    "Month": mo_idx,
                    "Year_Frac": mo_idx / 12.0,
                    "P5": float(np.percentile(w_mo, 5)),
                    "P25": float(np.percentile(w_mo, 25)),
                    "P50": float(np.percentile(w_mo, 50)),
                    "P75": float(np.percentile(w_mo, 75)),
                    "P95": float(np.percentile(w_mo, 95)),
                }
            )

        p5_val = float(np.percentile(cum_ret, 5))
        cvar_95 = float(cum_ret[cum_ret <= p5_val].mean())

        summary_rows.append(
            {
                "Portfolio": p,
                "P5 (Bear)": p5_val,
                "P25": float(np.percentile(cum_ret, 25)),
                "P50 (Median)": float(np.percentile(cum_ret, 50)),
                "P75": float(np.percentile(cum_ret, 75)),
                "P95 (Bull)": float(np.percentile(cum_ret, 95)),
                "CVaR 95%": cvar_95,
                "Median MaxDD": float(np.percentile(mdd_paths, 50)),
                "P5 MaxDD (Stress)": float(np.percentile(mdd_paths, 5)),
                "Prob > 0%": float((cum_ret > 0).mean()),
                "Active P5": float(np.percentile(active_cum, 5)) if p != REFERENCE_PROXY_COL else 0.0,
                "Active Median": float(np.percentile(active_cum, 50)) if p != REFERENCE_PROXY_COL else 0.0,
                "Active P95": float(np.percentile(active_cum, 95)) if p != REFERENCE_PROXY_COL else 0.0,
                "Prob Beat 70/30": float((active_cum > 0).mean()) if p != REFERENCE_PROXY_COL else np.nan,
            }
        )

    return MonthlySimulationOutput(
        summary_df=pd.DataFrame(summary_rows).set_index("Portfolio"),
        terminal_returns=terminal_returns,
        terminal_active=terminal_active,
        max_drawdowns=max_drawdowns,
        fan_df=pd.DataFrame(fan_rows),
        horizon_years=horizon_years,
        horizon_months=n_months,
        n_sims=n_sims,
        method=method,
        funding_rate=funding_rate,
        calibration_months=T,
    )


def compute_monthly_funding_sensitivity(
    monthly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    horizon_years: int = 1,
    method: str = "student_t",
    rates: Optional[List[float]] = None,
    n_sims: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Sweep forward funding rates under monthly-step simulation."""
    if rates is None:
        rates = [0.005, 0.0144, 0.025, 0.0303, 0.04, 0.05, 0.06]
    rows: List[Dict[str, Any]] = []
    for fr in rates:
        sim = run_monthly_forward_simulation(
            monthly_df,
            weights_df,
            horizon_years=horizon_years,
            n_sims=n_sims,
            method=method,
            funding_rate=fr,
            seed=seed,
        )
        for mix in weights_df.index:
            s = sim.summary_df.loc[mix]
            rows.append(
                {
                    "Funding Rate": fr,
                    "Portfolio": mix,
                    "Median Return": float(s["P50 (Median)"]),
                    "P5 (Bear)": float(s["P5 (Bear)"]),
                    "P5 MaxDD (Stress)": float(s["P5 MaxDD (Stress)"]),
                    "Active Median": float(s["Active Median"]),
                    "Active P5": float(s["Active P5"]),
                    "Active P95": float(s["Active P95"]),
                    "Prob Beat 70/30": float(s["Prob Beat 70/30"]),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. PAGE 3 ENGINE (MONTHLY DATA): Machine Learning Pattern & Signal Detection
# ---------------------------------------------------------------------------
def run_monthly_ml_regime_detection(
    monthly_df: pd.DataFrame,
    mix_names: List[str],
    n_regimes: int = 3,
    random_state: int = 42,
) -> MLRegimeOutput:
    """Detect latent macro market regimes using Gaussian Mixture Modeling (GMM) on monthly data."""
    reg_cols = [
        "Eq_Mom_12M",
        "Bond_Mom_12M",
        "Comm_Mom_12M",
        "Eq_Vol_6M",
        "Eq_Bond_Corr_12M",
        "Funding_Rate",
    ]
    keep_cols = ["Date"] + reg_cols + mix_names + [REFERENCE_PROXY_COL]
    reg_df = monthly_df[keep_cols].dropna().copy().reset_index(drop=True)

    X = StandardScaler().fit_transform(reg_df[reg_cols].values)
    gmm = GaussianMixture(
        n_components=n_regimes,
        covariance_type="full",
        random_state=random_state,
        n_init=15,
    )
    reg_df["Cluster"] = gmm.fit_predict(X)
    probs = gmm.predict_proba(X)

    centroids_raw = reg_df.groupby("Cluster")[reg_cols].mean()

    # Deterministic economic labeling of the 3 clusters
    high_rate_c = int(centroids_raw["Funding_Rate"].idxmax())
    remaining = [int(c) for c in centroids_raw.index if int(c) != high_rate_c]
    low_corr_c = int(centroids_raw.loc[remaining, "Eq_Bond_Corr_12M"].idxmin())
    boom_c = [c for c in remaining if c != low_corr_c][0]

    label_map = {
        low_corr_c: "Low-Rate / Bond-Diversified",
        boom_c: "Reflationary / Low-Vol Boom",
        high_rate_c: "Higher-Rate / Positive Corr",
    }

    reg_df["Regime"] = reg_df["Cluster"].map(label_map)
    for cid, lbl in label_map.items():
        reg_df[f"Prob_{lbl}"] = probs[:, cid]
    reg_df["Confidence"] = probs.max(axis=1)

    centroids_df = centroids_raw.rename(index=label_map).reindex(REGIME_ORDER)

    perf_rows: List[Dict[str, Any]] = []
    all_ports = mix_names + [REFERENCE_PROXY_COL]
    for lbl in REGIME_ORDER:
        sub = reg_df[reg_df["Regime"] == lbl]
        if sub.empty:
            continue
        for p in all_ports:
            ann_ret = float((1.0 + sub[p].mean()) ** 12 - 1.0)
            ann_vol = float(sub[p].std(ddof=1) * np.sqrt(12.0))
            act_ann = float((sub[p] - sub[REFERENCE_PROXY_COL]).mean() * 12.0)
            win_rate = float((sub[p] > sub[REFERENCE_PROXY_COL]).mean()) if p != REFERENCE_PROXY_COL else np.nan
            perf_rows.append(
                {
                    "Regime": lbl,
                    "Months": len(sub),
                    "Share of Sample": len(sub) / len(reg_df),
                    "Portfolio": p,
                    "Ann. Return": ann_ret,
                    "Ann. Volatility": ann_vol,
                    "Ann. Active vs 70/30": act_ann,
                    "Monthly Beat Rate": win_rate,
                }
            )

    reg_seq = reg_df["Regime"].values
    trans_mat = pd.crosstab(
        pd.Series(reg_seq[:-1], name="From"),
        pd.Series(reg_seq[1:], name="To"),
        normalize="index",
    ).reindex(index=REGIME_ORDER, columns=REGIME_ORDER, fill_value=0.0)

    latest = reg_df.iloc[-1]
    return MLRegimeOutput(
        timeline_df=reg_df,
        conditional_perf_df=pd.DataFrame(perf_rows),
        centroids_df=centroids_df,
        transition_matrix=trans_mat,
        latest_regime=str(latest["Regime"]),
        latest_confidence=float(latest["Confidence"]),
        latest_date=pd.Timestamp(latest["Date"]),
    )


def run_monthly_ml_anomaly_detection(
    monthly_df: pd.DataFrame,
    contamination: float = 0.07,
    random_state: int = 42,
) -> MLAnomalyOutput:
    """Detect tail-risk shocks and cross-asset anomalies via Isolation Forest on monthly data."""
    anom_df = monthly_df[["Date"] + INVESTABLE_ASSETS].copy().reset_index(drop=True)
    anom_df["Cross_Asset_Disp"] = anom_df[INVESTABLE_ASSETS].std(axis=1)
    feat_cols = INVESTABLE_ASSETS + ["Cross_Asset_Disp"]

    X = StandardScaler().fit_transform(anom_df[feat_cols].values)
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    anom_df["Anomaly_Flag"] = iso.fit_predict(X) == -1
    anom_df["Anomaly_Score"] = -iso.decision_function(X)

    top_anomalies = (
        anom_df.sort_values("Anomaly_Score", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    latest = anom_df.iloc[-1]
    return MLAnomalyOutput(
        timeline_df=anom_df,
        top_anomalies_df=top_anomalies,
        n_flagged=int(anom_df["Anomaly_Flag"].sum()),
        latest_date=pd.Timestamp(latest["Date"]),
        latest_score=float(latest["Anomaly_Score"]),
        latest_flagged=bool(latest["Anomaly_Flag"]),
    )


def run_monthly_ml_driver_signals(
    monthly_df: pd.DataFrame,
    mix_names: List[str],
    random_state: int = 42,
) -> MLDriverOutput:
    """Quantify macro signal drivers of 12M rolling active returns via Random Forest + Z-scores."""
    driver_cols = [
        "Funding_Rate",
        "Eq_Bond_Corr_12M",
        "Comm_Mom_12M",
        "Bond_Mom_12M",
        "Eq_Mom_12M",
        "Eq_Vol_6M",
    ]
    nice_names = {
        "Funding_Rate": "Funding Rate (+30bp)",
        "Eq_Bond_Corr_12M": "Stock–Bond 12M Corr",
        "Comm_Mom_12M": "Commodity 12M Mom",
        "Bond_Mom_12M": "Bond 12M Mom",
        "Eq_Mom_12M": "Equity 12M Mom",
        "Eq_Vol_6M": "Equity 6M Realized Vol",
    }

    target_cols = [f"{m}_Act12M" for m in mix_names]
    valid = monthly_df[["Date"] + driver_cols + target_cols].dropna().copy().reset_index(drop=True)

    imp_rows: List[Dict[str, Any]] = []
    r2_scores: Dict[str, float] = {}
    for mix in mix_names:
        rf = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=random_state)
        rf.fit(valid[driver_cols].values, valid[f"{mix}_Act12M"].values)
        r2_scores[mix] = float(rf.score(valid[driver_cols].values, valid[f"{mix}_Act12M"].values))
        for col, val in zip(driver_cols, rf.feature_importances_):
            imp_rows.append(
                {
                    "Portfolio": mix,
                    "Feature": nice_names[col],
                    "Importance": float(val),
                }
            )

    latest = valid.iloc[-1]
    sig_rows: List[Dict[str, Any]] = []
    for col in driver_cols:
        hist_mean = float(valid[col].mean())
        hist_std = float(valid[col].std(ddof=1))
        curr = float(latest[col])
        z = (curr - hist_mean) / hist_std if hist_std > 0 else 0.0
        status = "Elevated (+)" if z >= 0.75 else ("Depressed (−)" if z <= -0.75 else "Neutral")
        sig_rows.append(
            {
                "Macro Signal": nice_names[col],
                "Latest Value": curr,
                "Historical Mean": hist_mean,
                "Z-Score": z,
                "Signal State": status,
                "Is_Corr": col == "Eq_Bond_Corr_12M",
            }
        )

    return MLDriverOutput(
        importance_df=pd.DataFrame(imp_rows),
        r2_scores=r2_scores,
        live_signals_df=pd.DataFrame(sig_rows),
        latest_date=pd.Timestamp(latest["Date"]),
    )


def run_monthly_ml_pca_factors(
    monthly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
) -> MLPCAOutput:
    """Extract 3 sign-aligned orthogonal latent risk factors via PCA on monthly returns."""
    X = StandardScaler().fit_transform(monthly_df[INVESTABLE_ASSETS].values)
    pca = PCA(n_components=3).fit(X)
    comps = pca.components_.copy()

    # Sign-align for economic interpretability
    if comps[0, 1] < 0:  # PC1 positive on Public Equities
        comps[0] *= -1
    if comps[1, 2] < 0:  # PC2 positive on Commodity
        comps[1] *= -1
    if comps[2, 0] < 0:  # PC3 positive on Government Bond
        comps[2] *= -1

    factor_names = [
        f"PC1: Risk-On / Growth ({pca.explained_variance_ratio_[0]:.1%})",
        f"PC2: Inflation / Commodity ({pca.explained_variance_ratio_[1]:.1%})",
        f"PC3: Rates / Duration ({pca.explained_variance_ratio_[2]:.1%})",
    ]

    asset_loadings = pd.DataFrame(comps.T, index=INVESTABLE_ASSETS, columns=factor_names)

    port_exposures: Dict[str, np.ndarray] = {}
    for mix in weights_df.index:
        w = weights_df.loc[mix, INVESTABLE_ASSETS].values.astype(float)
        port_exposures[mix] = w @ comps.T
    port_exposures[REFERENCE_PROXY_COL] = np.array([0.30, 0.70, 0.0, 0.0, 0.0]) @ comps.T

    return MLPCAOutput(
        explained_variance=pd.Series(pca.explained_variance_ratio_, index=factor_names),
        asset_loadings_df=asset_loadings,
        portfolio_exposures_df=pd.DataFrame(port_exposures, index=factor_names).T,
    )




# ---------------------------------------------------------------------------
# 1B. PAGE 1 REGIME ENGINE (YEARLY DATA): 4 Economic Regimes & High/Low Vol
# ---------------------------------------------------------------------------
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


@dataclass
class Page1RegimeOutput:
    """Container for Page 1 4-Quadrant Economic Regimes and High/Low Vol Regimes."""

    yearly_classified_df: pd.DataFrame
    econ_summary_df: pd.DataFrame
    vol_summary_df: pd.DataFrame
    growth_median: float
    inflation_median: float
    vol_median: float


def compute_economic_and_vol_regimes(
    yearly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    portfolios: List[str],
    reference_col: str = REFERENCE_COL,
) -> Page1RegimeOutput:
    """Classify each calendar year into 4 Growth x Inflation regimes and High/Low Vol regimes.

    - Growth Proxy: Public Equities (ACWI) annual return vs. sample median.
    - Inflation Proxy: Commodity (DBC) annual return vs. sample median.
    - Volatility Proxy: Within-year annualized realized volatility of the 70/30 monthly proxy
      vs. sample median.
    """
    df = yearly_df.copy()
    df["Year_Int"] = df["Year"].str.extract(r"(\d{4})")[0].astype(int)

    # Within-year annualized realized volatility of 70/30 monthly proxy
    yr_vol = monthly_df.groupby("Year_Int")[REFERENCE_PROXY_COL].std(ddof=1) * np.sqrt(12.0)
    df["Realized_Vol"] = df["Year_Int"].map(yr_vol)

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

    return Page1RegimeOutput(
        yearly_classified_df=df,
        econ_summary_df=_summarize("Econ_Regime", ECON_REGIME_ORDER),
        vol_summary_df=_summarize("Vol_Regime", VOL_REGIME_ORDER),
        growth_median=growth_med,
        inflation_median=infl_med,
        vol_median=vol_med,
    )




# ---------------------------------------------------------------------------
# 1C. PAGE 1 FX ENGINE (YEARLY DATA): Local vs. FX Return Contribution (CAD)
# ---------------------------------------------------------------------------
ASSET_TO_ETF_LOCAL_MAP: Dict[str, str] = {
    "Government Bond": "XGB.TO",
    "Public Equities": "ACWI",
    "Commodity": "DBC",
    "Alternatives": "ALT_EW_Local",
    "Real Estate": "RWO",
}

USD_ASSETS: List[str] = ["Public Equities", "Commodity", "Alternatives", "Real Estate"]


@dataclass
class Page1FXOutput:
    """Container for Page 1 yearly FX return contribution analysis."""

    yearly_fx_df: pd.DataFrame
    summary_df: pd.DataFrame


def compute_fx_contribution(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    etf_returns_source: Union[str, Path, BinaryIO] = "etf_monthly_and_yearly_total_returns.xlsx",
    include_ytd: bool = False,
    n_years_cagr: float = 17.0,
) -> Page1FXOutput:
    """Decompose each mix's yearly CAD return into Local Return + FX Contribution.

    Exact additive yearly decomposition:
        FX_Contribution_t = Total_CAD_Return_t - Local_Return_t
    where Government Bond (XGB.TO) and CAD Funding have 0% FX impact.
    """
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

    return Page1FXOutput(
        yearly_fx_df=pd.DataFrame(yearly_data),
        summary_df=pd.DataFrame(summary_rows).set_index("Portfolio"),
    )




# ---------------------------------------------------------------------------
# 4B. PAGE 3 ENGINE (MONTHLY DATA): Tree-Based Explainable Bucket Regression
# ---------------------------------------------------------------------------
TREE_FEATURE_LABELS: Dict[str, str] = {
    "FX_Mom_3M": "FX: USD/CAD 3M Mom",
    "FX_Mom_12M": "FX: USD/CAD 12M Mom",
    "FX_Vol_6M": "FX: USD/CAD 6M Vol",
    "Eq_Mom_3M": "Mom: Equities 3M",
    "Eq_Mom_12M": "Mom: Equities 12M",
    "Bond_Mom_12M": "Mom: Gov Bonds 12M",
    "Comm_Mom_12M": "Mom: Commodity 12M",
    "Alt_Mom_12M": "Mom: Alternatives 12M",
    "RE_Mom_12M": "Mom: Real Estate 12M",
    "Eq_Vol_6M": "Risk: Equity 6M Vol",
    "Eq_Bond_Corr_12M": "Macro: Stock–Bond Corr",
    "Funding_Rate": "Macro: CAD Funding Rate",
    "Cross_Asset_Disp": "Risk: Cross-Asset Disp",
}

BUCKET_LABELS: Dict[int, str] = {
    1: "B1: Strong Bear",
    2: "B2: Mild Bear",
    3: "B3: Neutral / Flat",
    4: "B4: Mild Bull",
    5: "B5: Strong Bull",
}


@dataclass
class TreeBucketRegressionOutput:
    """Container for tree-based explainable forward bucketed-return regression."""

    summary_df: pd.DataFrame
    local_contribs_df: pd.DataFrame
    global_importance_df: pd.DataFrame
    oos_tracking_df: pd.DataFrame
    latest_date: pd.Timestamp
    forward_months: int


def _gbr_exact_tree_contributions(
    model: GradientBoostingRegressor,
    x_row: np.ndarray,
) -> Tuple[float, np.ndarray, float]:
    """Exact Saabas/TreeInterpreter additive path decomposition for GradientBoostingRegressor.

    Guarantees `base_val + contributions.sum() == model.predict(x_row)` to machine precision.
    """
    base_val = float(model.init_.predict(x_row.reshape(1, -1)).ravel()[0])
    contribs = np.zeros(len(x_row), dtype=float)
    lr = float(model.learning_rate)

    for est_arr in model.estimators_:
        tree = est_arr[0].tree_
        base_val += lr * float(tree.value[0].ravel()[0])
        node = 0
        while tree.children_left[node] != tree.children_right[node]:
            feat_idx = int(tree.feature[node])
            thresh = float(tree.threshold[node])
            next_node = (
                int(tree.children_left[node])
                if x_row[feat_idx] <= thresh
                else int(tree.children_right[node])
            )
            delta = float(tree.value[next_node].ravel()[0] - tree.value[node].ravel()[0])
            contribs[feat_idx] += lr * delta
            node = next_node

    pred = base_val + float(contribs.sum())
    return base_val, contribs, pred


def run_tree_explainable_bucket_regression(
    monthly_df: pd.DataFrame,
    portfolios: List[str],
    forward_months: int = 3,
    random_state: int = 42,
) -> TreeBucketRegressionOutput:
    """Train explainable Gradient Boosting Trees to predict forward return buckets (1–5).

    Uses FX (USD/CAD 3M/12M momentum & 6M vol), Cross-Asset Momentum, Volatility,
    Stock–Bond Correlation, CAD Funding Rate, and Cross-Asset Dispersion.
    Evaluates out-of-sample on a purged chronological 75%/25% split and extracts exact
    local tree-path feature contributions for the latest month.
    """
    feat_cols = list(TREE_FEATURE_LABELS.keys())
    latest_valid_feats = monthly_df[["Date"] + feat_cols].dropna().iloc[-1]
    latest_date = pd.Timestamp(latest_valid_feats["Date"])
    latest_x = latest_valid_feats[feat_cols].values.astype(float)

    summary_rows: List[Dict[str, Any]] = []
    local_rows: List[Dict[str, Any]] = []
    global_rows: List[Dict[str, Any]] = []
    oos_rows: List[Dict[str, Any]] = []

    for p in portfolios:
        fwd_ret = (1.0 + monthly_df[p]).rolling(forward_months).apply(np.prod, raw=True).shift(-forward_months) - 1.0
        df_p = monthly_df[["Date"] + feat_cols].copy()
        df_p["Fwd_Ret"] = fwd_ret
        valid = df_p.dropna().reset_index(drop=True)

        # Purged chronological 75% / 25% out-of-sample split
        split_idx = int(len(valid) * 0.75)
        train_df = valid.iloc[: split_idx - forward_months].copy()
        test_df = valid.iloc[split_idx:].copy()

        q_train = np.quantile(train_df["Fwd_Ret"].values, [0.2, 0.4, 0.6, 0.8])
        y_train = np.digitize(train_df["Fwd_Ret"].values, q_train) + 1
        y_test = np.digitize(test_df["Fwd_Ret"].values, q_train) + 1

        gbr_oos = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.04, max_depth=2, subsample=0.8, random_state=random_state
        )
        gbr_oos.fit(train_df[feat_cols].values, y_train)
        preds_oos = np.clip(gbr_oos.predict(test_df[feat_cols].values), 1.0, 5.0)

        mae_oos = float(mean_absolute_error(y_test, preds_oos))
        within1_oos = float(np.mean(np.abs(y_test - np.round(preds_oos)) <= 1))

        # OOS Permutation Importance
        perm = permutation_importance(
            gbr_oos, test_df[feat_cols].values, y_test, n_repeats=10, random_state=random_state
        )

        for dt_v, act_b, prd_b in zip(test_df["Date"], y_test, preds_oos):
            oos_rows.append(
                {
                    "Portfolio": p,
                    "Date": pd.Timestamp(dt_v),
                    "Actual Bucket": int(act_b),
                    "Predicted Bucket": float(prd_b),
                }
            )

        # Full model trained up to latest labeled month for live Sep 2026 forecast
        q_full = np.quantile(valid["Fwd_Ret"].values, [0.2, 0.4, 0.6, 0.8])
        y_full = np.digitize(valid["Fwd_Ret"].values, q_full) + 1
        gbr_full = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.04, max_depth=2, subsample=0.8, random_state=random_state
        )
        gbr_full.fit(valid[feat_cols].values, y_full)

        base_v, contribs, exact_pred = _gbr_exact_tree_contributions(gbr_full, latest_x)
        pred_clipped = float(np.clip(exact_pred, 1.0, 5.0))
        bucket_int = int(np.clip(round(pred_clipped), 1, 5))

        bucket_means = [float(valid.loc[y_full == b, "Fwd_Ret"].mean()) for b in range(1, 6)]
        implied_ret = float(np.interp(pred_clipped, [1, 2, 3, 4, 5], bucket_means))

        summary_rows.append(
            {
                "Portfolio": p,
                "Base Bucket": base_v,
                "Predicted Bucket (1–5)": pred_clipped,
                "Bucket Label": BUCKET_LABELS[bucket_int],
                f"Implied {forward_months}M Return": implied_ret,
                "OOS MAE (Buckets)": mae_oos,
                "Within-1-Bucket Acc": within1_oos,
            }
        )

        for idx_f, col in enumerate(feat_cols):
            lbl = TREE_FEATURE_LABELS[col]
            group = lbl.split(":")[0]
            local_rows.append(
                {
                    "Portfolio": p,
                    "Feature": lbl,
                    "Factor Group": group,
                    "Latest Value": float(latest_x[idx_f]),
                    "Contribution (Buckets)": float(contribs[idx_f]),
                }
            )
            global_rows.append(
                {
                    "Portfolio": p,
                    "Feature": lbl,
                    "Factor Group": group,
                    "Tree Split Importance": float(gbr_full.feature_importances_[idx_f]),
                    "OOS Perm Importance": float(max(0.0, perm.importances_mean[idx_f])),
                }
            )

    return TreeBucketRegressionOutput(
        summary_df=pd.DataFrame(summary_rows).set_index("Portfolio"),
        local_contribs_df=pd.DataFrame(local_rows),
        global_importance_df=pd.DataFrame(global_rows),
        oos_tracking_df=pd.DataFrame(oos_rows),
        latest_date=latest_date,
        forward_months=forward_months,
    )


# ---------------------------------------------------------------------------
# 4C. PAGE 3 ENGINE (MONTHLY DATA): Regime-Conditioned Future Performance
# ---------------------------------------------------------------------------
@dataclass
class RegimeFuturePerformanceOutput:
    """Container for future portfolio performance conditioned on 4 Econ & 2 Vol Regimes."""

    econ_future_df: pd.DataFrame
    vol_future_df: pd.DataFrame
    latest_econ_regime: str
    latest_vol_regime: str
    latest_vol_value: float
    growth_median: float
    inflation_median: float
    vol_median: float
    horizon_years: int
    funding_rate: float
    latest_date: pd.Timestamp


def compute_regime_conditioned_future_performance(
    monthly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    horizon_years: int = 1,
    funding_rate: float = 0.0303,
    n_sims: int = 4000,
    method: str = "student_t",
    seed: int = 42,
) -> RegimeFuturePerformanceOutput:
    """Simulate future performance conditional on each of the 4 Economic Regimes & High/Low Vol.

    Classifies monthly observations using rolling 6M Growth (ACWI), 6M Inflation (DBC),
    and 6M realized 70/30 volatility vs. sample medians, then runs correlated monthly
    simulations calibrated strictly to each regime's return distribution.
    """
    reg_df = monthly_df.dropna(subset=["Growth_6M", "Infl_6M", "Vol7030_6M"]).copy().reset_index(drop=True)
    g_med = float(reg_df["Growth_6M"].median())
    i_med = float(reg_df["Infl_6M"].median())
    v_med = float(reg_df["Vol7030_6M"].median())

    def _econ4(r: pd.Series) -> str:
        hg = r["Growth_6M"] >= g_med
        hi = r["Infl_6M"] >= i_med
        if hg and not hi:
            return "High Growth / Low Inflation (Goldilocks)"
        if hg and hi:
            return "High Growth / High Inflation (Reflation)"
        if not hg and not hi:
            return "Low Growth / Low Inflation (Slowdown)"
        return "Low Growth / High Inflation (Stagflation)"

    reg_df["Econ_Regime"] = reg_df.apply(_econ4, axis=1)
    reg_df["Vol_Regime"] = np.where(reg_df["Vol7030_6M"] >= v_med, "High Volatility", "Low Volatility")

    def _run_group(group_col: str, order: List[str]) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for idx_r, r_lbl in enumerate(order):
            sub = reg_df[reg_df[group_col] == r_lbl]
            if len(sub) < 6:
                continue
            sim = run_monthly_forward_simulation(
                sub,
                weights_df,
                horizon_years=horizon_years,
                n_sims=n_sims,
                method=method,
                funding_rate=funding_rate,
                seed=seed + idx_r,
            )
            for p, srow in sim.summary_df.iterrows():
                rows.append(
                    {
                        "Regime": r_lbl,
                        "Sample Months": len(sub),
                        "Portfolio": p,
                        "P5 (Bear)": float(srow["P5 (Bear)"]),
                        "P50 (Median)": float(srow["P50 (Median)"]),
                        "P95 (Bull)": float(srow["P95 (Bull)"]),
                        "Active Median": float(srow["Active Median"]),
                        "Prob Beat 70/30": float(srow["Prob Beat 70/30"]) if pd.notna(srow["Prob Beat 70/30"]) else np.nan,
                        "P5 MaxDD (Stress)": float(srow["P5 MaxDD (Stress)"]),
                    }
                )
        return pd.DataFrame(rows)

    econ_future = _run_group("Econ_Regime", ECON_REGIME_ORDER)
    vol_future = _run_group("Vol_Regime", VOL_REGIME_ORDER)

    latest = reg_df.iloc[-1]
    return RegimeFuturePerformanceOutput(
        econ_future_df=econ_future,
        vol_future_df=vol_future,
        latest_econ_regime=str(latest["Econ_Regime"]),
        latest_vol_regime=str(latest["Vol_Regime"]),
        latest_vol_value=float(latest["Vol7030_6M"]),
        growth_median=g_med,
        inflation_median=i_med,
        vol_median=v_med,
        horizon_years=horizon_years,
        funding_rate=funding_rate,
        latest_date=pd.Timestamp(latest["Date"]),
    )


if __name__ == "__main__":
    ds_yr = load_and_prepare_data(include_ytd=False)
    print("=== PAGE 1 (YEARLY DATA: 2009–2025) ===")
    m_yr = compute_summary_metrics(ds_yr.yearly_df, ds_yr.all_portfolios, ds_yr.n_years_cagr)
    print(m_yr[["CAGR", "Volatility", "Sharpe Ratio", "Max Yearly Drawdown", "Active CAGR", "Tracking Error"]].to_string(float_format=lambda x: f"{x:.4f}"))

    ds_mo = load_monthly_portfolio_data(include_ytd=True)
    print(f"\n=== PAGE 2 (MONTHLY DATA: {ds_mo.n_months} Months, 5Y Student-t, Funding=3.03%) ===")
    sim5 = run_monthly_forward_simulation(ds_mo.monthly_df, ds_mo.weights_df, horizon_years=5, funding_rate=0.0303)
    print(sim5.summary_df[["P5 (Bear)", "P50 (Median)", "P95 (Bull)", "P5 MaxDD (Stress)", "Active P5", "Active Median", "Active P95", "Prob Beat 70/30"]].to_string(float_format=lambda x: f"{x:.2%}"))

    print(f"\n=== PAGE 3 (MONTHLY ML ENGINE: {ds_mo.n_months} Months) ===")
    reg = run_monthly_ml_regime_detection(ds_mo.monthly_df, ds_mo.mix_names)
    anom = run_monthly_ml_anomaly_detection(ds_mo.monthly_df)
    drv = run_monthly_ml_driver_signals(ds_mo.monthly_df, ds_mo.mix_names)
    pca_out = run_monthly_ml_pca_factors(ds_mo.monthly_df, ds_mo.weights_df)
    print(f"Latest ML Regime ({reg.latest_date.strftime('%Y-%m')}): {reg.latest_regime} ({reg.latest_confidence:.1%} conf)")
    print(f"Anomaly Flagged Months: {anom.n_flagged}/{ds_mo.n_months} | Latest Score: {anom.latest_score:+.3f} (Flagged={anom.latest_flagged})")
    print(f"Monthly PCA Variance Explained (3 factors): {pca_out.explained_variance.sum():.1%}")
