from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 8: Retraining trigger and promotion")
    parser.add_argument("--baseline-metrics", type=Path, default=Path("models/baseline_metrics.json"))
    parser.add_argument("--current-metrics", type=Path, default=Path("reports/phase4_metrics.json"))
    parser.add_argument("--drift-report", type=Path, default=Path("reports/phase6_drift_report.json"))
    parser.add_argument("--auc-drop-threshold", type=float, default=0.05)
    parser.add_argument("--psi-count-threshold", type=int, default=1)
    parser.add_argument("--base-rate-baseline", type=float, default=None)
    parser.add_argument("--base-rate-current", type=float, default=None)
    parser.add_argument("--base-rate-shift", type=float, default=0.01)
    parser.add_argument("--run-retrain", action="store_true")
    return parser.parse_args()


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main():
    args = parse_args()

    baseline = load_json(args.baseline_metrics)
    current = load_json(args.current_metrics)
    drift = load_json(args.drift_report)

    if current is None:
        raise SystemExit("Missing current metrics. Run phase4_train_model.py first.")

    if baseline is None:
        # Initialize baseline if not present
        args.baseline_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.baseline_metrics.write_text(json.dumps(current, indent=2))
        print(f"Baseline metrics initialized at {args.baseline_metrics}")
        return

    triggers = []

    auc_drop = (baseline["roc_auc"] - current["roc_auc"]) / max(1e-9, baseline["roc_auc"])
    if auc_drop > args.auc_drop_threshold:
        triggers.append(f"AUC drop {auc_drop:.3f} > {args.auc_drop_threshold}")

    if drift and "summary" in drift:
        psi_count = drift["summary"].get("psi_gt_0_2", 0)
        if psi_count >= args.psi_count_threshold:
            triggers.append(f"PSI count {psi_count} >= {args.psi_count_threshold}")

    if args.base_rate_baseline is not None and args.base_rate_current is not None:
        if abs(args.base_rate_current - args.base_rate_baseline) > args.base_rate_shift:
            triggers.append("Base rate shift exceeded threshold")

    if triggers:
        print("Retrain triggers fired:")
        for t in triggers:
            print(f"- {t}")
    else:
        print("No retrain triggers fired.")
        return

    if args.run_retrain:
        env = os.environ.copy()
        env.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
        env.setdefault("MLFLOW_EXPERIMENT_NAME", "fraud-detection")

        print("Running retrain...")
        subprocess.run([
            "python",
            "scripts/phase4_train_model.py",
        ], check=True, env=env)

        # Reload metrics after retrain
        current = load_json(args.current_metrics)
        if current is None:
            raise SystemExit("Retrain completed but metrics file missing.")

    # Promote if expected loss improved
    if current["expected_loss"] < baseline["expected_loss"]:
        args.baseline_metrics.write_text(json.dumps(current, indent=2))
        print("Promotion decision: PROMOTED (lower expected loss)")
    else:
        print("Promotion decision: NOT PROMOTED (no loss improvement)")


if __name__ == "__main__":
    main()
