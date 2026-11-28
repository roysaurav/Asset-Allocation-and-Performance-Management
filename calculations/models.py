"""Dataclass containers for Page 1 and Page 2 analytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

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
