from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
import joblib

from fraud.config import Paths, TARGET_COL, TIME_COL, ID_COL, COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE
from fraud.problem_framing import find_optimal_threshold
from fraud.modeling import select_numeric_features, fill_missing_with_median, compute_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 4: Train and evaluate baseline fraud model")
    parser.add_argument("--sample", type=float, default=None, help="Optional fraction of data to sample")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = Paths()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")

    train_path = paths.data_processed / "train_features.csv.gz"
    val_path = paths.data_processed / "valid_features.csv.gz"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    if args.sample:
        train_df = train_df.sample(frac=args.sample, random_state=args.seed)
        val_df = val_df.sample(frac=args.sample, random_state=args.seed)

    exclude = (TARGET_COL, TIME_COL, ID_COL)

    X_train = select_numeric_features(train_df, exclude=exclude)
    y_train = train_df[TARGET_COL].astype(int).values
    X_val = select_numeric_features(val_df, exclude=exclude)
    y_val = val_df[TARGET_COL].astype(int).values

    # Save medians from training for consistent inference preprocessing
    train_medians = X_train.median(numeric_only=True).to_dict()
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)

    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.1,
        max_iter=200,
        random_state=args.seed,
    )

    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_val)[:, 1]

    best_t, best_loss = find_optimal_threshold(
        y_true=y_val,
        y_proba=y_proba,
        cost_fp=COST_FALSE_POSITIVE,
        cost_fn=COST_FALSE_NEGATIVE,
    )

    metrics = compute_metrics(
        y_true=y_val,
        y_proba=y_proba,
        threshold=best_t,
        expected_loss=best_loss,
        k=0.01,
    )

    report = {
        "roc_auc": metrics.roc_auc,
        "pr_auc": metrics.pr_auc,
        "precision_at_k": metrics.precision_at_k,
        "threshold": metrics.threshold,
        "expected_loss": metrics.expected_loss,
        "cost_false_negative": COST_FALSE_NEGATIVE,
        "cost_false_positive": COST_FALSE_POSITIVE,
        "n_train": int(len(train_df)),
        "n_valid": int(len(val_df)),
    }

    paths.reports.mkdir(parents=True, exist_ok=True)
    report_path = paths.reports / "phase4_metrics.json"
    report_path.write_text(json.dumps(report, indent=2))

    model_dir = paths.base_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "baseline_hgb.joblib"
    joblib.dump(model, model_path)

    feature_cols_path = model_dir / "feature_columns.json"
    feature_cols_path.write_text(json.dumps(list(X_train.columns), indent=2))

    medians_path = model_dir / "feature_medians.json"
    medians_path.write_text(json.dumps(train_medians, indent=2))

    # Feature importance via permutation importance (validation set)
    perm = permutation_importance(
        model,
        X_val,
        y_val,
        n_repeats=5,
        random_state=args.seed,
        n_jobs=-1,
        scoring="roc_auc",
    )
    fi_df = pd.DataFrame(
        {
            "feature": X_val.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    fi_path = paths.reports / "feature_importance.csv"
    fi_df.to_csv(fi_path, index=False)

    # MLflow tracking + registry
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name="baseline_hgb"):
            mlflow.log_params(
                {
                    "model": "HistGradientBoostingClassifier",
                    "max_depth": 6,
                    "learning_rate": 0.1,
                    "max_iter": 200,
                    "seed": args.seed,
                    "cost_false_negative": COST_FALSE_NEGATIVE,
                    "cost_false_positive": COST_FALSE_POSITIVE,
                }
            )
            mlflow.log_metrics(
                {
                    "roc_auc": metrics.roc_auc,
                    "pr_auc": metrics.pr_auc,
                    "precision_at_k": metrics.precision_at_k,
                    "expected_loss": metrics.expected_loss,
                }
            )

            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(feature_cols_path))
            mlflow.log_artifact(str(medians_path))
            mlflow.log_artifact(str(fi_path))

            mlflow.sklearn.log_model(model, artifact_path="model")

            client = MlflowClient()
            model_name = "fraud-hgb"
            run_id = mlflow.active_run().info.run_id
            model_uri = f"runs:/{run_id}/model"
            try:
                client.create_registered_model(model_name)
            except Exception:
                pass
            client.create_model_version(name=model_name, source=model_uri, run_id=run_id)
    except Exception as exc:
        print(f"MLflow logging skipped: {exc}")

    print("Saved:")
    print(f"  {model_path}")
    print(f"  {feature_cols_path}")
    print(f"  {medians_path}")
    print(f"  {report_path}")
    print(f"  {fi_path}")


if __name__ == "__main__":
    main()
