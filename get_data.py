import numpy as np
import pandas as pd
import yfinance as yf

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CAD_TICKERS = ["XGB.TO"]
USD_TICKERS = ["ACWI", "DBC", "IGF", "PSP", "QAI", "RWO"]
FX_TICKER = "CAD=X"  # Yahoo Finance quote: CAD per 1 USD (USD/CAD)

ALL_TICKERS = CAD_TICKERS + USD_TICKERS + [FX_TICKER]
ETF_TICKERS = CAD_TICKERS + USD_TICKERS
ALT_TICKERS = ["IGF", "PSP", "QAI"]

# Start in Dec 2008 so Jan 2009 monthly return is calculated from Dec 2008 close.
# End is exclusive in yfinance: "2026-10-01" captures through Sep 30, 2026.
START_DATE = "2008-12-01"
END_DATE = "2026-10-01"

OUTPUT_EXCEL = "etf_monthly_and_yearly_total_returns.xlsx"


# =============================================================================
# 2. DOWNLOAD DAILY TOTAL-RETURN (ADJUSTED) PRICES
# =============================================================================
def download_adjusted_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download daily split- and dividend-adjusted close prices from Yahoo Finance.
    Daily downloads + month-end resampling prevent timestamp mismatches between
    TSX (XGB.TO) and US-listed ETFs.
    """
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,   # Reinvested dividends & splits included in 'Close'
        progress=False,
        actions=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = tickers

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices.sort_index()


# =============================================================================
# 3. HELPER: COMPOUND MONTHLY RETURNS INTO TOTAL YEARLY RETURNS
# =============================================================================
def compute_yearly_total_returns(monthly_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compound monthly total returns into calendar-year total returns:
        R_year = prod(1 + r_m) - 1

    - Full years (2009–2025): requires all 12 monthly observations so partial-year
      launches (e.g., QAI launching Mar 25, 2009) return NaN instead of a distorted
      partial-year figure.
    - Final partial year (2026): compounds all available months (Jan–Sep) and labels
      the row '2026 YTD (Jan–Sep)' to match Case Study.xlsx.
    """
    yearly_rows = {}
    last_year = monthly_returns.index.year.max()

    for year, grp in monthly_returns.groupby(monthly_returns.index.year):
        n_months_in_year = len(grp)
        required_months = n_months_in_year if year == last_year else 12

        row = {}
        for col in grp.columns:
            valid = grp[col].dropna()
            if len(valid) == required_months:
                row[col] = (1.0 + valid).prod() - 1.0
            else:
                row[col] = float("nan")

        if year == last_year and n_months_in_year < 12:
            start_m = grp.index.min().strftime("%b")
            end_m = grp.index.max().strftime("%b")
            label = f"{year} YTD ({start_m}–{end_m})"
        else:
            label = str(year)

        yearly_rows[label] = row

    yearly_df = pd.DataFrame.from_dict(yearly_rows, orient="index")
    yearly_df.index.name = "Year"
    return yearly_df


# =============================================================================
# 4. COMPUTE MONTHLY & YEARLY TOTAL RETURNS (CAD AND LOCAL CURRENCY)
# =============================================================================
def compute_all_returns(daily_prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Handle pandas >= 2.2 ("ME") vs older pandas ("M") automatically
    pandas_ver = tuple(map(int, pd.__version__.split(".")[:2]))
    month_end_freq = "ME" if pandas_ver >= (2, 2) else "M"

    # Forward-fill single-day US/Canada exchange holiday gaps (does not backfill leading NaNs)
    daily_aligned = daily_prices.ffill()

    # Month-end prices from Dec 2008 through Sep 2026
    monthly_prices_local = daily_aligned.resample(month_end_freq).last()
    monthly_prices_local = monthly_prices_local.loc["2008-12-31":"2026-09-30"]

    # Local-currency monthly total returns
    monthly_returns_local = monthly_prices_local[ETF_TICKERS].pct_change().iloc[1:]

    # FX series (USD/CAD) and monthly FX return
    monthly_fx = monthly_prices_local[FX_TICKER]
    monthly_fx_return = monthly_fx.pct_change().iloc[1:]

    # Convert USD ETF total-return prices to CAD: P_CAD = P_USD * (CAD per 1 USD)
    monthly_prices_cad = monthly_prices_local[ETF_TICKERS].copy()
    for ticker in USD_TICKERS:
        monthly_prices_cad[ticker] = monthly_prices_cad[ticker] * monthly_fx

    # CAD-denominated monthly total returns: (1 + R_USD) * (1 + R_USDCAD) - 1
    monthly_returns_cad = monthly_prices_cad.pct_change().iloc[1:]

    # Equal-weight Alternatives composite (averages IGF & PSP in Jan–Mar 2009 before QAI)
    monthly_returns_cad["ALT_EW_CAD"] = monthly_returns_cad[ALT_TICKERS].mean(axis=1, skipna=True)
    monthly_returns_local["ALT_EW_Local"] = monthly_returns_local[ALT_TICKERS].mean(axis=1, skipna=True)

    # -------------------------------------------------------------------------
    # Total Yearly Returns (CAD, Local Currency, and Annual FX Impact)
    # -------------------------------------------------------------------------
    yearly_returns_cad = compute_yearly_total_returns(monthly_returns_cad)
    yearly_returns_local = compute_yearly_total_returns(monthly_returns_local)
    yearly_fx_return = compute_yearly_total_returns(
        monthly_fx_return.to_frame(name="USDCAD_FX_Return")
    )

    # Append annual USD/CAD return to yearly CAD table for currency attribution
    yearly_returns_cad["USDCAD_FX_Return"] = yearly_fx_return["USDCAD_FX_Return"]

    # -------------------------------------------------------------------------
    # Performance & Data Quality Summary (CAD Total Return)
    # -------------------------------------------------------------------------
    summary_cols = ETF_TICKERS + ["ALT_EW_CAD"]
    summary_rows = []
    for col in summary_cols:
        m_ret = monthly_returns_cad[col].dropna()
        y_ret = yearly_returns_cad[col].dropna()
        n_months = len(m_ret)

        cum_total_return = (1.0 + m_ret).prod() - 1.0
        cagr = (1.0 + cum_total_return) ** (12.0 / n_months) - 1.0
        ann_vol = m_ret.std(ddof=1) * np.sqrt(12)

        summary_rows.append({
            "Ticker": col,
            "Currency_Basis": (
                "CAD" if col in CAD_TICKERS
                else ("USD -> CAD (Equal-Wt Blend)" if col == "ALT_EW_CAD" else "USD -> CAD")
            ),
            "First_Valid_Month": m_ret.index.min().strftime("%Y-%m-%d"),
            "Last_Valid_Month": m_ret.index.max().strftime("%Y-%m-%d"),
            "Valid_Months": n_months,
            "Missing_Months": int(monthly_returns_cad[col].isna().sum()),
            "Cumulative_Total_Return_CAD": cum_total_return,
            "Annualized_Return_CAGR_CAD": cagr,
            "Annualized_Volatility_CAD": ann_vol,
            "Best_Year_Return_CAD": y_ret.max(),
            "Best_Year": y_ret.idxmax(),
            "Worst_Year_Return_CAD": y_ret.min(),
            "Worst_Year": y_ret.idxmin(),
            "Positive_Years_Pct": (y_ret > 0).mean(),
        })

    summary_df = pd.DataFrame(summary_rows).set_index("Ticker")

    # Add FX column to monthly FX tab
    monthly_fx_df = pd.DataFrame({
        "USDCAD_Rate": monthly_fx,
        "USDCAD_Monthly_Return": monthly_fx.pct_change(),
    })

    return {
        "monthly_returns_cad": monthly_returns_cad,
        "yearly_returns_cad": yearly_returns_cad,
        "monthly_returns_local": monthly_returns_local,
        "yearly_returns_local": yearly_returns_local,
        "monthly_prices_cad": monthly_prices_cad,
        "monthly_fx": monthly_fx_df,
        "summary": summary_df,
    }


# =============================================================================
# 5. EXPORT TO FORMATTED EXCEL WORKBOOK
# =============================================================================
def export_to_excel(results: dict[str, pd.DataFrame], filename: str) -> None:
    pct_sheets = {
        "Monthly_Returns_CAD",
        "Yearly_Returns_CAD",
        "Monthly_Returns_Local",
        "Yearly_Returns_Local",
    }

    with pd.ExcelWriter(filename, engine="openpyxl", date_format="yyyy-mm-dd") as writer:
        results["monthly_returns_cad"].to_excel(writer, sheet_name="Monthly_Returns_CAD")
        results["yearly_returns_cad"].to_excel(writer, sheet_name="Yearly_Returns_CAD")
        results["monthly_returns_local"].to_excel(writer, sheet_name="Monthly_Returns_Local")
        results["yearly_returns_local"].to_excel(writer, sheet_name="Yearly_Returns_Local")
        results["monthly_prices_cad"].to_excel(writer, sheet_name="Monthly_Prices_CAD")
        results["monthly_fx"].to_excel(writer, sheet_name="Monthly_FX_USDCAD")
        results["summary"].to_excel(writer, sheet_name="Summary_and_Data_Quality")

        # Apply clean percentage formatting to return sheets
        for sheet_name in pct_sheets:
            ws = writer.sheets[sheet_name]
            for row in ws.iter_rows(min_row=2, min_col=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "0.00%"

        # Format percentage columns on Summary tab
        ws_sum = writer.sheets["Summary_and_Data_Quality"]
        pct_headers = {
            "Cumulative_Total_Return_CAD",
            "Annualized_Return_CAGR_CAD",
            "Annualized_Volatility_CAD",
            "Best_Year_Return_CAD",
            "Worst_Year_Return_CAD",
            "Positive_Years_Pct",
        }
        for col_idx, cell in enumerate(ws_sum[1], start=1):
            if cell.value in pct_headers:
                for row_idx in range(2, ws_sum.max_row + 1):
                    val_cell = ws_sum.cell(row=row_idx, column=col_idx)
                    if isinstance(val_cell.value, (int, float)):
                        val_cell.number_format = "0.00%"

    print(f"Saved formatted Excel workbook to: {filename}")


# =============================================================================
# 6. MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("Downloading adjusted daily price history from Yahoo Finance...")
    daily_prices = download_adjusted_closes(ALL_TICKERS, START_DATE, END_DATE)

    print("Computing monthly and total yearly returns (CAD & Local)...")
    results = compute_all_returns(daily_prices)

    print("\n--- Total Yearly Returns (CAD) ---")
    print((results["yearly_returns_cad"] * 100).round(2).to_string())

    print("\n--- Summary Statistics (CAD Total Return) ---")
    print(results["summary"].to_string())

    export_to_excel(results, OUTPUT_EXCEL)