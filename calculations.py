"""Yearly CAD Portfolio Analytics, Forward Gain/Loss Simulator & ML Signal Engine.

Reads `Case Study.xlsx` and `etf_monthly_and_yearly_total_returns.xlsx` (Yearly_Returns_CAD)
to power a strictly 3-page Streamlit dashboard using yearly CAD total return data:

1. Historical Performance, Risk & Mix Profiles vs. 70/30 Reference Portfolio
2. Future Potential Gain/Loss Range Simulation (Student-t Monte Carlo / Bootstrap / Gaussian)
3. Machine Learning Pattern & Signal Detection on Yearly Data (K-Means Regimes,
   Isolation Forest Anomaly Detection, RidgeCV + Random Forest Signal Drivers, and PCA)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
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
FUNDING_COL: str = "Cash and Funding"
RF_COL: str = "Risk-Free Proxy"
FUNDING_SPREAD_BPS: float = 0.0030  # Funding rate quoted at +30 bps over cash/Rf

YEARLY_REGIME_ORDER: List[str] = [
    "Low-Rate / Steady Growth",
    "Inflation / Commodity Shock",
    "Higher-Rate / Equity Boom",
]


@dataclass
class PortfolioDataset:
    """Container holding parsed raw inputs and computed yearly portfolio returns."""

    weights_df: pd.DataFrame
    yearly_df: pd.DataFrame
    mix_names: List[str]
    all_portfolios: List[str]
    include_ytd: bool
    prorate_ytd_funding: bool
    n_years_cagr: float


@dataclass
class SimulationOutput:
    """Container for forward gain/loss simulation outputs."""

    summary_df: pd.DataFrame
    terminal_returns: Dict[str, np.ndarray]
    terminal_active: Dict[str, np.ndarray]
    fan_df: pd.DataFrame
    horizon_years: int
    n_sims: int
    method: str
    funding_rate: float


@dataclass
class YearlyMLRegimeOutput:
    """Container for K-Means yearly macro regime clustering."""

    timeline_df: pd.DataFrame
    conditional_perf_df: pd.DataFrame
    centroids_df: pd.DataFrame
    latest_year: str
    latest_regime: str


@dataclass
class YearlyMLAnomalyOutput:
    """Container for Isolation Forest yearly tail-risk / outlier detection."""

    timeline_df: pd.DataFrame
    top_anomalies_df: pd.DataFrame
    n_flagged: int
    latest_year: str
    latest_score: float
    latest_flagged: bool


@dataclass
class YearlyMLDriverOutput:
    """Container for RidgeCV (LOOCV) + Random Forest active-return signal drivers."""

    sensitivity_df: pd.DataFrame
    importance_df: pd.DataFrame
    loocv_r2: Dict[str, float]
    live_signals_df: pd.DataFrame
    latest_year: str


@dataclass
class YearlyMLPCAOutput:
    """Container for sign-aligned yearly PCA latent risk factors."""

    explained_variance: pd.Series
    asset_loadings_df: pd.DataFrame
    portfolio_exposures_df: pd.DataFrame


# ---------------------------------------------------------------------------
# 1. Historical Yearly Data Loading, Performance, Risk & Mix Profiles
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


def compute_summary_metrics(
    yearly_df: pd.DataFrame,
    portfolios: List[str],
    n_years_cagr: float,
    reference_col: str = REFERENCE_COL,
    rf_col: str = RF_COL,
) -> pd.DataFrame:
    """Compute comprehensive absolute and benchmark-relative historical risk/return metrics."""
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


def get_stress_years_table(
    yearly_df: pd.DataFrame,
    portfolios: List[str],
    stress_years: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter yearly returns to key historical stress and regime years."""
    if stress_years is None:
        stress_years = ["2011", "2013", "2018", "2020", "2021", "2022", "2024", "2026 YTD (Jan–Sep)"]
    sub = yearly_df.loc[yearly_df["Year"].isin(stress_years), ["Year"] + portfolios + [FUNDING_COL]].copy()
    return sub.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Forward Potential Gain/Loss Range Simulation Engine (Yearly Calibration)
# ---------------------------------------------------------------------------
def run_forward_simulation(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    horizon_years: int = 5,
    n_sims: int = 10000,
    method: str = "student_t",
    funding_rate: float = 0.0303,
    vol_multiplier: float = 1.0,
    seed: int = 42,
) -> SimulationOutput:
    """Simulate future multi-year absolute and active gain/loss ranges vs. 70/30."""
    rng = np.random.default_rng(seed)
    sim_cols = INVESTABLE_ASSETS + [REFERENCE_COL]
    hist_df = (
        yearly_df.loc[~yearly_df["Is_YTD"], sim_cols]
        if "Is_YTD" in yearly_df.columns
        else yearly_df[sim_cols]
    )

    if method in ("student_t", "monte_carlo"):
        mu = hist_df.mean().values
        cov = hist_df.cov().values * (vol_multiplier ** 2)
        if method == "student_t":
            df_t = 7.0
            cov_scale = cov * (df_t - 2.0) / df_t
            z = rng.multivariate_normal(np.zeros(len(sim_cols)), cov_scale, size=(n_sims, horizon_years))
            chi2 = rng.chisquare(df_t, size=(n_sims, horizon_years, 1))
            draws = mu + z / np.sqrt(chi2 / df_t)
        else:
            draws = rng.multivariate_normal(mu, cov, size=(n_sims, horizon_years))
    elif method == "bootstrap":
        hist_mat = hist_df.values
        if vol_multiplier != 1.0:
            mean_vec = hist_mat.mean(axis=0, keepdims=True)
            hist_mat = mean_vec + (hist_mat - mean_vec) * vol_multiplier
        idx = rng.integers(0, len(hist_mat), size=(n_sims, horizon_years))
        draws = hist_mat[idx]
    else:
        raise ValueError(f"Unsupported simulation method: {method}")

    asset_draws = draws[:, :, : len(INVESTABLE_ASSETS)]
    ref_yr = np.clip(draws[:, :, -1], -0.95, None)
    ref_paths = np.concatenate([np.ones((n_sims, 1)), np.cumprod(1.0 + ref_yr, axis=1)], axis=1)
    ref_cum = ref_paths[:, -1] - 1.0

    terminal_returns: Dict[str, np.ndarray] = {}
    terminal_active: Dict[str, np.ndarray] = {}
    fan_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    all_ports = weights_df.index.tolist() + [REFERENCE_COL]

    for p in all_ports:
        if p == REFERENCE_COL:
            paths = ref_paths
            cum_ret = ref_cum
            active_cum = np.zeros(n_sims)
        else:
            w_assets = weights_df.loc[p, INVESTABLE_ASSETS].values.astype(float)
            w_fund = float(weights_df.loc[p, FUNDING_COL])
            mix_yr = np.tensordot(asset_draws, w_assets, axes=([2], [0])) + w_fund * funding_rate
            mix_yr = np.clip(mix_yr, -0.95, None)
            paths = np.concatenate([np.ones((n_sims, 1)), np.cumprod(1.0 + mix_yr, axis=1)], axis=1)
            cum_ret = paths[:, -1] - 1.0
            active_cum = cum_ret - ref_cum

        terminal_returns[p] = cum_ret
        terminal_active[p] = active_cum

        for yr in range(horizon_years + 1):
            w_yr = 100.0 * paths[:, yr]
            fan_rows.append(
                {
                    "Portfolio": p,
                    "Year": yr,
                    "P5": float(np.percentile(w_yr, 5)),
                    "P25": float(np.percentile(w_yr, 25)),
                    "P50": float(np.percentile(w_yr, 50)),
                    "P75": float(np.percentile(w_yr, 75)),
                    "P95": float(np.percentile(w_yr, 95)),
                }
            )

        p5_val = float(np.percentile(cum_ret, 5))
        cvar_95 = float(cum_ret[cum_ret <= p5_val].mean())
        ann_p5 = float((1.0 + p5_val) ** (1.0 / horizon_years) - 1.0)
        ann_med = float((1.0 + float(np.percentile(cum_ret, 50))) ** (1.0 / horizon_years) - 1.0)
        ann_p95 = float((1.0 + float(np.percentile(cum_ret, 95))) ** (1.0 / horizon_years) - 1.0)

        summary_rows.append(
            {
                "Portfolio": p,
                "P5 (Bear)": p5_val,
                "P25": float(np.percentile(cum_ret, 25)),
                "P50 (Median)": float(np.percentile(cum_ret, 50)),
                "P75": float(np.percentile(cum_ret, 75)),
                "P95 (Bull)": float(np.percentile(cum_ret, 95)),
                "CVaR 95%": cvar_95,
                "Ann. P5": ann_p5,
                "Ann. Median": ann_med,
                "Ann. P95": ann_p95,
                "Prob > 0%": float((cum_ret > 0).mean()),
                "Active P5": float(np.percentile(active_cum, 5)) if p != REFERENCE_COL else 0.0,
                "Active Median": float(np.percentile(active_cum, 50)) if p != REFERENCE_COL else 0.0,
                "Active P95": float(np.percentile(active_cum, 95)) if p != REFERENCE_COL else 0.0,
                "Prob Beat 70/30": float((active_cum > 0).mean()) if p != REFERENCE_COL else np.nan,
            }
        )

    return SimulationOutput(
        summary_df=pd.DataFrame(summary_rows).set_index("Portfolio"),
        terminal_returns=terminal_returns,
        terminal_active=terminal_active,
        fan_df=pd.DataFrame(fan_rows),
        horizon_years=horizon_years,
        n_sims=n_sims,
        method=method,
        funding_rate=funding_rate,
    )


def compute_funding_sensitivity(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    horizon_years: int = 1,
    method: str = "student_t",
    rates: Optional[List[float]] = None,
    n_sims: int = 6000,
    seed: int = 42,
) -> pd.DataFrame:
    """Sweep expected funding rates to measure active median & win-probability sensitivity."""
    if rates is None:
        rates = [0.005, 0.0144, 0.025, 0.0303, 0.04, 0.05, 0.06]
    rows: List[Dict[str, Any]] = []
    for fr in rates:
        sim = run_forward_simulation(
            yearly_df,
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
                    "Active Median": float(s["Active Median"]),
                    "Active P5": float(s["Active P5"]),
                    "Active P95": float(s["Active P95"]),
                    "Prob Beat 70/30": float(s["Prob Beat 70/30"]),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Machine Learning Pattern & Signal Detection Engine (Strictly Yearly Data)
# ---------------------------------------------------------------------------
def run_yearly_ml_regime_detection(
    yearly_df: pd.DataFrame,
    mix_names: List[str],
    random_state: int = 42,
) -> YearlyMLRegimeOutput:
    """Cluster calendar years into 3 macro regimes via K-Means on yearly returns & funding."""
    reg_cols = ["Public Equities", "Government Bond", "Commodity", FUNDING_COL]
    df = yearly_df[["Year"] + reg_cols + mix_names + [REFERENCE_COL]].copy().reset_index(drop=True)

    X = StandardScaler().fit_transform(df[reg_cols].values)
    km = KMeans(n_clusters=3, n_init=30, random_state=random_state)
    df["Cluster"] = km.fit_predict(X)

    centroids_raw = df.groupby("Cluster")[reg_cols].mean()

    # Deterministic economic labeling of yearly regimes:
    # 1. Highest Commodity return -> Inflation / Commodity Shock
    # 2. Highest Funding Rate among remaining -> Higher-Rate / Equity Boom
    # 3. Remaining -> Low-Rate / Steady Growth
    infl_c = int(centroids_raw["Commodity"].idxmax())
    remaining = [int(c) for c in centroids_raw.index if int(c) != infl_c]
    high_rate_c = int(centroids_raw.loc[remaining, FUNDING_COL].idxmax())
    low_rate_c = [c for c in remaining if c != high_rate_c][0]

    label_map = {
        low_rate_c: "Low-Rate / Steady Growth",
        infl_c: "Inflation / Commodity Shock",
        high_rate_c: "Higher-Rate / Equity Boom",
    }

    df["Regime"] = df["Cluster"].map(label_map)
    centroids_df = centroids_raw.rename(index=label_map).reindex(YEARLY_REGIME_ORDER)

    perf_rows: List[Dict[str, Any]] = []
    all_ports = mix_names + [REFERENCE_COL]
    for lbl in YEARLY_REGIME_ORDER:
        sub = df[df["Regime"] == lbl]
        if sub.empty:
            continue
        yrs_txt = ", ".join(sub["Year"].tolist())
        for p in all_ports:
            mean_ret = float(sub[p].mean())
            act_mean = float((sub[p] - sub[REFERENCE_COL]).mean())
            win_rate = float((sub[p] > sub[REFERENCE_COL]).mean()) if p != REFERENCE_COL else np.nan
            perf_rows.append(
                {
                    "Regime": lbl,
                    "Years Count": len(sub),
                    "Years Included": yrs_txt,
                    "Portfolio": p,
                    "Mean Annual Return": mean_ret,
                    "Mean Active vs 70/30": act_mean,
                    "Beat 70/30 Rate": win_rate,
                }
            )

    latest = df.iloc[-1]
    return YearlyMLRegimeOutput(
        timeline_df=df,
        conditional_perf_df=pd.DataFrame(perf_rows),
        centroids_df=centroids_df,
        latest_year=str(latest["Year"]),
        latest_regime=str(latest["Regime"]),
    )


def run_yearly_ml_anomaly_detection(
    yearly_df: pd.DataFrame,
    contamination: float = 0.15,
    random_state: int = 42,
) -> YearlyMLAnomalyOutput:
    """Detect tail-risk & cross-asset dislocation years via Isolation Forest on yearly data."""
    feat_base = INVESTABLE_ASSETS + [FUNDING_COL]
    anom_df = yearly_df[["Year"] + feat_base].copy().reset_index(drop=True)
    anom_df["Cross_Asset_Disp"] = anom_df[INVESTABLE_ASSETS].std(axis=1)
    feat_cols = feat_base + ["Cross_Asset_Disp"]

    X = StandardScaler().fit_transform(anom_df[feat_cols].values)
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    anom_df["Anomaly_Flag"] = iso.fit_predict(X) == -1
    anom_df["Anomaly_Score"] = -iso.decision_function(X)

    top_anomalies = (
        anom_df.sort_values("Anomaly_Score", ascending=False)
        .head(6)
        .reset_index(drop=True)
    )
    latest = anom_df.iloc[-1]
    return YearlyMLAnomalyOutput(
        timeline_df=anom_df,
        top_anomalies_df=top_anomalies,
        n_flagged=int(anom_df["Anomaly_Flag"].sum()),
        latest_year=str(latest["Year"]),
        latest_score=float(latest["Anomaly_Score"]),
        latest_flagged=bool(latest["Anomaly_Flag"]),
    )


def run_yearly_ml_driver_signals(
    yearly_df: pd.DataFrame,
    mix_names: List[str],
    random_state: int = 42,
) -> YearlyMLDriverOutput:
    """Estimate yearly macro signal sensitivities (RidgeCV + LOOCV & Random Forest)."""
    macro_cols = ["Public Equities", "Government Bond", "Commodity", FUNDING_COL]
    nice_names = {
        "Public Equities": "Global Equity Return (ACWI)",
        "Government Bond": "Gov Bond Return (XGB.TO)",
        "Commodity": "Commodity Return (DBC)",
        FUNDING_COL: "Funding Rate (+30bp)",
    }

    df = yearly_df[["Year"] + macro_cols + mix_names + [REFERENCE_COL]].copy().reset_index(drop=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[macro_cols].values)

    sens_rows: List[Dict[str, Any]] = []
    imp_rows: List[Dict[str, Any]] = []
    loocv_r2: Dict[str, float] = {}

    alphas = np.logspace(-2, 2, 40)
    for mix in mix_names:
        y = (df[mix] - df[REFERENCE_COL]).values
        ridge = RidgeCV(alphas=alphas).fit(X, y)
        loo_preds = cross_val_predict(RidgeCV(alphas=alphas), X, y, cv=LeaveOneOut())
        loocv_r2[mix] = float(r2_score(y, loo_preds))

        rf = RandomForestRegressor(n_estimators=200, max_depth=3, random_state=random_state).fit(X, y)
        for col, coef, imp in zip(macro_cols, ridge.coef_, rf.feature_importances_):
            sens_rows.append(
                {
                    "Portfolio": mix,
                    "Macro Signal": nice_names[col],
                    "Active Impact (+1σ)": float(coef),
                }
            )
            imp_rows.append(
                {
                    "Portfolio": mix,
                    "Macro Signal": nice_names[col],
                    "RF Importance": float(imp),
                }
            )

    latest = df.iloc[-1]
    sig_rows: List[Dict[str, Any]] = []
    for col in macro_cols:
        hist_mean = float(df[col].mean())
        hist_std = float(df[col].std(ddof=1))
        curr = float(latest[col])
        z = (curr - hist_mean) / hist_std if hist_std > 0 else 0.0
        state = "Elevated (+)" if z >= 0.75 else ("Depressed (−)" if z <= -0.75 else "Neutral")
        sig_rows.append(
            {
                "Macro Signal": nice_names[col],
                "Latest Value": curr,
                "Historical Mean": hist_mean,
                "Z-Score": z,
                "Signal State": state,
            }
        )

    return YearlyMLDriverOutput(
        sensitivity_df=pd.DataFrame(sens_rows),
        importance_df=pd.DataFrame(imp_rows),
        loocv_r2=loocv_r2,
        live_signals_df=pd.DataFrame(sig_rows),
        latest_year=str(latest["Year"]),
    )


def run_yearly_ml_pca_factors(
    yearly_df: pd.DataFrame,
    weights_df: pd.DataFrame,
) -> YearlyMLPCAOutput:
    """Extract 3 sign-aligned orthogonal latent risk factors via PCA on yearly returns."""
    X = StandardScaler().fit_transform(yearly_df[INVESTABLE_ASSETS].values)
    pca = PCA(n_components=3).fit(X)
    comps = pca.components_.copy()

    # Deterministic sign alignment
    if comps[0, 1] < 0:  # PC1 positive on Public Equities
        comps[0] *= -1
    if comps[1, 2] < 0:  # PC2 positive on Commodity
        comps[1] *= -1
    if comps[2, 4] < 0:  # PC3 positive on Real Estate
        comps[2] *= -1

    factor_names = [
        f"PC1: Risk-On / Growth ({pca.explained_variance_ratio_[0]:.1%})",
        f"PC2: Inflation / Commodity vs Bonds ({pca.explained_variance_ratio_[1]:.1%})",
        f"PC3: Real Estate / Hard Assets ({pca.explained_variance_ratio_[2]:.1%})",
    ]

    asset_loadings = pd.DataFrame(comps.T, index=INVESTABLE_ASSETS, columns=factor_names)

    port_exposures: Dict[str, np.ndarray] = {}
    for mix in weights_df.index:
        w = weights_df.loc[mix, INVESTABLE_ASSETS].values.astype(float)
        port_exposures[mix] = w @ comps.T
    port_exposures[REFERENCE_COL] = np.array([0.30, 0.70, 0.0, 0.0, 0.0]) @ comps.T

    return YearlyMLPCAOutput(
        explained_variance=pd.Series(pca.explained_variance_ratio_, index=factor_names),
        asset_loadings_df=asset_loadings,
        portfolio_exposures_df=pd.DataFrame(port_exposures, index=factor_names).T,
    )


if __name__ == "__main__":
    ds = load_and_prepare_data(include_ytd=False)
    print("=== PAGE 1: HISTORICAL YEARLY PERFORMANCE & RISK (2009–2025) ===")
    m = compute_summary_metrics(ds.yearly_df, ds.all_portfolios, ds.n_years_cagr)
    print(m[["CAGR", "Volatility", "Sharpe Ratio", "Sortino Ratio", "Max Yearly Drawdown", "Active CAGR", "Tracking Error", "Info Ratio (Arith)"]].to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n=== PAGE 2: FORWARD 5-YEAR GAIN/LOSS RANGE (Student-t, Funding=3.03%) ===")
    sim5 = run_forward_simulation(ds.yearly_df, ds.weights_df, horizon_years=5, funding_rate=0.0303)
    print(sim5.summary_df[["P5 (Bear)", "P50 (Median)", "P95 (Bull)", "Active P5", "Active Median", "Active P95", "Prob Beat 70/30"]].to_string(float_format=lambda x: f"{x:.2%}"))

    print("\n=== PAGE 3: YEARLY ML REGIMES, ANOMALIES, SIGNALS & PCA ===")
    reg = run_yearly_ml_regime_detection(ds.yearly_df, ds.mix_names)
    anom = run_yearly_ml_anomaly_detection(ds.yearly_df)
    drv = run_yearly_ml_driver_signals(ds.yearly_df, ds.mix_names)
    pca_out = run_yearly_ml_pca_factors(ds.yearly_df, ds.weights_df)
    print(f"Latest Year ({reg.latest_year}) Regime: {reg.latest_regime}")
    print(f"Flagged Anomaly Years ({anom.n_flagged}/{len(ds.yearly_df)}):", anom.timeline_df.loc[anom.timeline_df["Anomaly_Flag"], "Year"].tolist())
    print(f"Yearly PCA Explained Variance (3 factors): {pca_out.explained_variance.sum():.1%}")
