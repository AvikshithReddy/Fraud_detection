from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd


def _safe_percentile_bins(expected: np.ndarray, bins: int = 10) -> np.ndarray:
    qs = np.linspace(0, 100, bins + 1)
    edges = np.percentile(expected, qs)
    edges = np.unique(edges)
    if len(edges) < 3:
        # fallback: add small jitter to create bins
        min_v, max_v = np.min(expected), np.max(expected)
        edges = np.linspace(min_v, max_v + 1e-6, bins + 1)
    return edges


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return float("nan")

    edges = _safe_percentile_bins(expected, bins=bins)

    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)

    expected_perc = expected_counts / max(1, expected_counts.sum())
    actual_perc = actual_counts / max(1, actual_counts.sum())

    # Avoid division by zero
    expected_perc = np.clip(expected_perc, 1e-6, 1)
    actual_perc = np.clip(actual_perc, 1e-6, 1)

    value = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
    return float(value)


def ks_statistic(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return float("nan")

    data_all = np.sort(np.concatenate([expected, actual]))
    cdf_expected = np.searchsorted(np.sort(expected), data_all, side="right") / len(expected)
    cdf_actual = np.searchsorted(np.sort(actual), data_all, side="right") / len(actual)
    return float(np.max(np.abs(cdf_expected - cdf_actual)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> Dict[str, Dict[str, float]]:
    report: Dict[str, Dict[str, float]] = {}
    numeric_cols = reference.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        ref = reference[col].to_numpy(dtype=float)
        cur = current[col].to_numpy(dtype=float)
        report[col] = {
            "psi": psi(ref, cur, bins=bins),
            "ks": ks_statistic(ref, cur),
        }

    return report
