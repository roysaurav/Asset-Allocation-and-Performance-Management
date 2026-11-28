"""Medallion Architecture Excel Export Engine (Bronze / Silver / Gold)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .constants import (
    BUCKET_RANGE_LABELS,
    BUCKET_SHORT_LABELS,
    FACTOR_GROUPS,
    FEATURE_DISPLAY_NAMES,
    FEATURE_TO_GROUP,
    FUNDING_COL,
    PREDICTION_HORIZONS,
    REFERENCE_PROXY_COL,
)
from .data_loader import load_and_prepare_data, load_within_year_realized_vol
from .decision_tree import (
    _forward_cum_return,
    assign_return_bucket,
    build_factor_matrix,
    load_monthly_factor_dataset,
    run_decision_tree_suite,
)
from .performance import (
    compute_active_returns,
    compute_asset_class_stats,
    compute_attribution,
    compute_economic_and_vol_regimes,
    compute_funding_drag,
    compute_fx_contribution,
    compute_summary_metrics,
    compute_wealth_and_drawdowns,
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
