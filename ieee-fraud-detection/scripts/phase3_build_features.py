from __future__ import annotations

import json
import os
from pathlib import Path
import pandas as pd

from fraud.config import Paths, TIME_COL, TARGET_COL, ENTITY_KEY_COLS, TARGET_ENCODING_COLS
from fraud.feature_engineering import (
    add_basic_features,
    add_velocity_features,
    fit_target_encoder,
    apply_target_encoder,
    add_group_aggregates,
)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def main():
    paths = Paths()
    ensure_dir(paths.data_processed)
    ensure_dir(paths.reports)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")

    train_path = paths.data_processed / "train.csv.gz"
    val_path = paths.data_processed / "valid.csv.gz"
    test_path = paths.data_processed / "test.csv.gz"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    # Basic features
    train_df = add_basic_features(train_df)
    val_df = add_basic_features(val_df)
    test_df = add_basic_features(test_df)

    # Velocity features on entity keys
    train_df = add_velocity_features(train_df, time_col=TIME_COL, key_cols=ENTITY_KEY_COLS)
    val_df = add_velocity_features(val_df, time_col=TIME_COL, key_cols=ENTITY_KEY_COLS)
    test_df = add_velocity_features(test_df, time_col=TIME_COL, key_cols=ENTITY_KEY_COLS)

    # Target encoding on email domains (fit on train only)
    encoder = fit_target_encoder(train_df, cols=TARGET_ENCODING_COLS, target_col=TARGET_COL)
    train_df = apply_target_encoder(train_df, encoder)
    val_df = apply_target_encoder(val_df, encoder)
    test_df = apply_target_encoder(test_df, encoder)

    # Group aggregates
    train_df = add_group_aggregates(train_df, key_cols=ENTITY_KEY_COLS)
    val_df = add_group_aggregates(val_df, key_cols=ENTITY_KEY_COLS)
    test_df = add_group_aggregates(test_df, key_cols=ENTITY_KEY_COLS)

    train_out = paths.data_processed / "train_features.csv.gz"
    val_out = paths.data_processed / "valid_features.csv.gz"
    test_out = paths.data_processed / "test_features.csv.gz"

    train_df.to_csv(train_out, index=False, compression="gzip")
    val_df.to_csv(val_out, index=False, compression="gzip")
    test_df.to_csv(test_out, index=False, compression="gzip")

    meta = {
        "entity_key_cols": ENTITY_KEY_COLS,
        "target_encoding_cols": TARGET_ENCODING_COLS,
        "feature_count": int(train_df.shape[1]),
    }
    (paths.reports / "phase3_feature_metadata.json").write_text(json.dumps(meta, indent=2))

    # MLflow logging
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name="phase3_feature_engineering"):
            mlflow.log_params(
                {
                    "entity_key_cols": ",".join(ENTITY_KEY_COLS),
                    "target_encoding_cols": ",".join(TARGET_ENCODING_COLS),
                    "train_rows": int(len(train_df)),
                    "valid_rows": int(len(val_df)),
                    "test_rows": int(len(test_df)),
                }
            )
            mlflow.log_artifact(str(paths.reports / "phase3_feature_metadata.json"))
    except Exception as exc:
        print(f"MLflow logging skipped: {exc}")

    print("Saved:")
    print(f"  {train_out}")
    print(f"  {val_out}")
    print(f"  {test_out}")


if __name__ == "__main__":
    main()
