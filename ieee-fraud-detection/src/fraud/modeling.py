from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve


@dataclass
class ModelMetrics:
    roc_auc: float
    pr_auc: float
    precision_at_k: float
    threshold: float
    expected_loss: float


def compute_precision_at_k(y_true: np.ndarray, y_proba: np.ndarray, k: float = 0.01) -> float:
    if not 0 < k < 1:
        raise ValueError("k must be in (0,1)")
    n = len(y_true)
    cutoff = max(1, int(n * k))
    idx = np.argsort(y_proba)[::-1][:cutoff]
    return float(y_true[idx].mean())


def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    expected_loss: float,
    k: float = 0.01,
) -> ModelMetrics:
    roc = float(roc_auc_score(y_true, y_proba))
    pr = float(average_precision_score(y_true, y_proba))
    p_at_k = float(compute_precision_at_k(y_true, y_proba, k=k))
    return ModelMetrics(
        roc_auc=roc,
        pr_auc=pr,
        precision_at_k=p_at_k,
        threshold=float(threshold),
        expected_loss=float(expected_loss),
    )


def select_numeric_features(df: pd.DataFrame, exclude: Tuple[str, ...]) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    keep = [c for c in numeric_cols if c not in exclude]
    return df[keep]


def fill_missing_with_median(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(df.median(numeric_only=True))
