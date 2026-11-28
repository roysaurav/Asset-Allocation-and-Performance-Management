"""Monthly data loader, factor engineering, and decision tree engine (Page 2)."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

from .constants import (
    ASSET_TO_ETF_LOCAL_MAP,
    ASSET_TO_ETF_MAP,
    BUCKET_RANGE_LABELS,
    BUCKET_SHORT_LABELS,
    FACTOR_GROUPS,
    FEATURE_DISPLAY_NAMES,
    FEATURE_TO_GROUP,
    FUNDING_COL,
    FUNDING_SPREAD_BPS,
    INVESTABLE_ASSETS,
    NON_PCT_FEATURES,
    PREDICTION_HORIZONS,
    REFERENCE_PROXY_COL,
    RETURN_BUCKETS,
    RF_COL,
    USD_ASSETS,
)
from .data_loader import load_asset_mix_weights
from .models import (
    DecisionTreeHorizonResult,
    DecisionTreeSuiteResult,
    MonthlyFactorDataset,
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
