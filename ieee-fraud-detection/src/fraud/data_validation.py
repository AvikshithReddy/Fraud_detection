from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import pandas as pd


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    missingness: dict[str, float]


def _require_columns(df: pd.DataFrame, required: Iterable[str], name: str, errors: list[str]):
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"{name} missing columns: {missing}")


def _require_unique_id(df: pd.DataFrame, id_col: str, name: str, errors: list[str]):
    if id_col in df.columns:
        dupes = df[id_col].duplicated().sum()
        if dupes > 0:
            errors.append(f"{name} has {dupes} duplicate {id_col} values")


def _require_binary_target(df: pd.DataFrame, target_col: str, errors: list[str]):
    if target_col in df.columns:
        vals = set(df[target_col].dropna().unique().tolist())
        if not vals.issubset({0, 1}):
            errors.append(f"{target_col} has non-binary values: {sorted(vals)}")


def _require_nonnegative(df: pd.DataFrame, col: str, errors: list[str]):
    if col in df.columns:
        if (df[col] < 0).any():
            errors.append(f"{col} has negative values")


def _missingness(df: pd.DataFrame, cols: Iterable[str]) -> dict[str, float]:
    out = {}
    for c in cols:
        if c in df.columns:
            out[c] = float(df[c].isna().mean())
    return out


def validate_transactions(tx_df: pd.DataFrame, required_cols: Iterable[str], target_col: str, amt_col: str) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []

    _require_columns(tx_df, required_cols, "transactions", errors)
    _require_unique_id(tx_df, "TransactionID", "transactions", errors)
    _require_binary_target(tx_df, target_col, errors)
    _require_nonnegative(tx_df, amt_col, errors)

    miss = _missingness(tx_df, required_cols)
    ok = len(errors) == 0
    return ValidationReport(ok=ok, errors=errors, warnings=warnings, missingness=miss)


def validate_identities(id_df: pd.DataFrame, required_cols: Iterable[str]) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []

    _require_columns(id_df, required_cols, "identities", errors)
    _require_unique_id(id_df, "TransactionID", "identities", errors)

    miss = _missingness(id_df, required_cols)
    ok = len(errors) == 0
    return ValidationReport(ok=ok, errors=errors, warnings=warnings, missingness=miss)
