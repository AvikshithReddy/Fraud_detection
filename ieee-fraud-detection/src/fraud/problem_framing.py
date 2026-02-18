import numpy as np


def expected_loss(y_true, y_proba, threshold, cost_fp, cost_fn):
    """
    Compute expected loss for a given threshold.
    y_true: array-like of {0,1}
    y_proba: array-like of probabilities
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return fp * cost_fp + fn * cost_fn


def find_optimal_threshold(y_true, y_proba, cost_fp, cost_fn, grid_size=200):
    thresholds = np.linspace(0.0, 1.0, grid_size)
    losses = [expected_loss(y_true, y_proba, t, cost_fp, cost_fn) for t in thresholds]
    best_idx = int(np.argmin(losses))
    return thresholds[best_idx], losses[best_idx]


def cost_matrix(cost_fp, cost_fn):
    """Return a simple cost matrix dict."""
    return {
        "false_positive": float(cost_fp),
        "false_negative": float(cost_fn),
    }
