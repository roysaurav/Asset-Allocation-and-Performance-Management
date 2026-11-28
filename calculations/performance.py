"""Performance, risk, attribution, FX, and regime calculations (Page 1)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .constants import (
    ASSET_DISPLAY_ORDER,
    ASSET_TO_ETF_LOCAL_MAP,
    ASSET_TO_ETF_MAP,
    ECON_REGIME_ORDER,
    FUNDING_COL,
    INVESTABLE_ASSETS,
    REFERENCE_COL,
    RF_COL,
    USD_ASSETS,
    VOL_REGIME_ORDER,
)
from .models import FXContributionOutput, PortfolioDataset, RegimeAnalysisOutput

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
