from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fraud.config import Paths, TARGET_COL, TIME_COL, ID_COL, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE
from fraud.problem_framing import expected_loss, find_optimal_threshold


def main():
    paths = Paths()
    model_dir = paths.base_dir / "models"

    model_path = model_dir / "baseline_hgb.joblib"
    feature_cols_path = model_dir / "feature_columns.json"
    medians_path = model_dir / "feature_medians.json"

    val_path = paths.data_processed / "valid_features.csv.gz"
    val_df = pd.read_csv(val_path)

    y_true = val_df[TARGET_COL].astype(int).to_numpy()

    import joblib

    model = joblib.load(model_path)
    feature_cols = json.loads(feature_cols_path.read_text())
    medians = json.loads(medians_path.read_text())

    X_val = val_df[feature_cols].fillna(medians)
    y_proba = model.predict_proba(X_val)[:, 1]

    # Precision-Recall curve
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="#1f77b4", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(True, alpha=0.3)
    pr_path = paths.reports / "pr_curve.png"
    plt.tight_layout()
    plt.savefig(pr_path, dpi=150)
    plt.close()

    # Expected loss vs threshold
    grid = np.linspace(0.0, 1.0, 200)
    losses = [expected_loss(y_true, y_proba, t, COST_FALSE_POSITIVE, COST_FALSE_NEGATIVE) for t in grid]

    best_t, best_loss = find_optimal_threshold(y_true, y_proba, COST_FALSE_POSITIVE, COST_FALSE_NEGATIVE)

    plt.figure(figsize=(6, 5))
    plt.plot(grid, losses, color="#ff7f0e", linewidth=2)
    plt.axvline(best_t, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Threshold")
    plt.ylabel("Expected Loss")
    plt.title("Expected Loss vs Threshold")
    plt.grid(True, alpha=0.3)
    loss_path = paths.reports / "threshold_loss.png"
    plt.tight_layout()
    plt.savefig(loss_path, dpi=150)
    plt.close()

    # Confusion metrics at best threshold
    y_pred = (y_proba >= best_t).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision_at_t = tp / max(1, (tp + fp))
    recall_at_t = tp / max(1, (tp + fn))

    summary = {
        "threshold": float(best_t),
        "expected_loss": float(best_loss),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_at_threshold": float(precision_at_t),
        "recall_at_threshold": float(recall_at_t),
        "pr_curve_path": str(pr_path),
        "loss_curve_path": str(loss_path),
    }

    (paths.reports / "phase4_eval_summary.json").write_text(json.dumps(summary, indent=2))

    print("Saved:")
    print(f"  {pr_path}")
    print(f"  {loss_path}")
    print(f"  {paths.reports / 'phase4_eval_summary.json'}")


if __name__ == "__main__":
    main()
