"""Portfolio Analytics Engine: Page 1 (Yearly CAD) & Page 2 (Monthly Decision Tree Return-Bucket Forecast)."""

from __future__ import annotations

from .constants import (
    ASSET_DISPLAY_ORDER,
    ASSET_TO_ETF_LOCAL_MAP,
    ASSET_TO_ETF_MAP,
    BUCKET_RANGE_LABELS,
    BUCKET_SHORT_LABELS,
    ECON_REGIME_ORDER,
    FACTOR_GROUPS,
    FEATURE_DISPLAY_NAMES,
    FEATURE_TO_GROUP,
    FUNDING_COL,
    FUNDING_SPREAD_BPS,
    INVESTABLE_ASSETS,
    NON_PCT_FEATURES,
    PREDICTION_HORIZONS,
    REFERENCE_COL,
    REFERENCE_PROXY_COL,
    RETURN_BUCKETS,
    RF_COL,
    USD_ASSETS,
    VOL_REGIME_ORDER,
)
from .data_loader import (
    load_and_prepare_data,
    load_asset_mix_weights,
    load_within_year_realized_vol,
)
from .decision_tree import (
    assign_return_bucket,
    build_factor_matrix,
    load_monthly_factor_dataset,
    run_decision_tree_for_horizon,
    run_decision_tree_suite,
)
from .excel_export import (
    MEDALLION_LAYER_STYLES,
    build_medallion_excel_bytes,
    collect_medallion_tables,
    export_medallion_workbook,
)
from .models import (
    DecisionTreeHorizonResult,
    DecisionTreeSuiteResult,
    FXContributionOutput,
    MonthlyFactorDataset,
    PortfolioDataset,
    RegimeAnalysisOutput,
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
