from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pandas as pd

from fraud.config import Paths
from fraud.monitoring import drift_report


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 6: Drift report")
    parser.add_argument("--reference", type=Path, default=None, help="Reference dataset")
    parser.add_argument("--current", type=Path, default=None, help="Current dataset")
    parser.add_argument("--bins", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = Paths()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")

    ref_path = args.reference or (paths.data_processed / "train_features.csv.gz")
    cur_path = args.current or (paths.data_processed / "valid_features.csv.gz")

    ref_df = pd.read_csv(ref_path)
    cur_df = pd.read_csv(cur_path)

    report = drift_report(ref_df, cur_df, bins=args.bins)

    summary = {
        "psi_gt_0_2": sum(1 for v in report.values() if v["psi"] > 0.2),
        "ks_gt_0_1": sum(1 for v in report.values() if v["ks"] > 0.1),
        "feature_count": len(report),
        "reference": str(ref_path),
        "current": str(cur_path),
    }

    out = {
        "summary": summary,
        "features": report,
    }

    paths.reports.mkdir(parents=True, exist_ok=True)
    out_path = paths.reports / "phase6_drift_report.json"
    out_path.write_text(json.dumps(out, indent=2))

    # MLflow logging
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name="phase6_drift_report"):
            mlflow.log_params(
                {
                    "reference": str(ref_path),
                    "current": str(cur_path),
                    "bins": args.bins,
                }
            )
            mlflow.log_metrics(
                {
                    "psi_gt_0_2": summary["psi_gt_0_2"],
                    "ks_gt_0_1": summary["ks_gt_0_1"],
                    "feature_count": summary["feature_count"],
                }
            )
            mlflow.log_artifact(str(out_path))
    except Exception as exc:
        print(f"MLflow logging skipped: {exc}")

    print("Saved:")
    print(f"  {out_path}")


if __name__ == "__main__":
    main()
