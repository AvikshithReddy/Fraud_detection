from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable
import pandas as pd
import numpy as np


@dataclass(frozen=True)
class TargetEncoder:
    global_mean: float
    mappings: Dict[str, pd.Series]
    alpha: float


def _safe_str(val) -> str:
    if pd.isna(val):
        return "-1"
    return str(val)


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "TransactionAmt" in out.columns:
        out["TransactionAmt_log"] = np.log1p(out["TransactionAmt"])
    return out


def add_velocity_features(df: pd.DataFrame, time_col: str, key_cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    key_cols = list(key_cols)
    key_name = "_key_" + "_".join(key_cols)

    out[key_name] = out[key_cols].astype(object).apply(lambda r: "_".join(_safe_str(v) for v in r), axis=1)
    out = out.sort_values(time_col).reset_index(drop=True)

    grp = out.groupby(key_name, sort=False)

    out["tx_count_so_far"] = grp.cumcount()
    out["time_since_prev"] = grp[time_col].diff().fillna(0)

    rolling_amt = grp["TransactionAmt"].rolling(window=5, min_periods=1)
    out["amt_mean_5"] = rolling_amt.mean().reset_index(level=0, drop=True)
    out["amt_std_5"] = rolling_amt.std().fillna(0).reset_index(level=0, drop=True)

    # Cleanup helper key
    out.drop(columns=[key_name], inplace=True)
    return out


def fit_target_encoder(train_df: pd.DataFrame, cols: Iterable[str], target_col: str, alpha: float = 10.0) -> TargetEncoder:
    cols = list(cols)
    global_mean = float(train_df[target_col].mean())
    mappings: Dict[str, pd.Series] = {}

    for col in cols:
        stats = train_df.groupby(col, dropna=False)[target_col].agg(["mean", "count"])
        smooth = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)
        mappings[col] = smooth

    return TargetEncoder(global_mean=global_mean, mappings=mappings, alpha=alpha)


def apply_target_encoder(df: pd.DataFrame, encoder: TargetEncoder) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in encoder.mappings.items():
        new_col = f"{col}_te"
        out[new_col] = out[col].map(mapping).fillna(encoder.global_mean)
    return out


def add_group_aggregates(df: pd.DataFrame, key_cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    key_cols = list(key_cols)
    grp = out.groupby(key_cols, dropna=False)

    out["group_tx_count"] = grp["TransactionID"].transform("count")
    out["group_amt_mean"] = grp["TransactionAmt"].transform("mean")
    out["group_amt_sum"] = grp["TransactionAmt"].transform("sum")
    return out
