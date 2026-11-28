"""Constants, mappings, and factor definitions for portfolio analytics."""

from __future__ import annotations

from typing import Dict, List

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
