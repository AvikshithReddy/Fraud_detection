from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from fraud.config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE
from fraud.problem_framing import cost_matrix, find_optimal_threshold


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1: Problem framing and cost-based thresholding")
    parser.add_argument(
        "--preds",
        type=Path,
        default=None,
        help="Optional CSV with columns [y_true, y_proba] or [isFraud, proba]",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cm = cost_matrix(COST_FALSE_POSITIVE, COST_FALSE_NEGATIVE)
    print("Cost matrix:", cm)

    if args.preds is None:
        print("No predictions file provided. Provide --preds to compute an optimal threshold.")
        return

    df = pd.read_csv(args.preds)
    if "y_true" in df.columns:
        y_true = df["y_true"]
    elif "isFraud" in df.columns:
        y_true = df["isFraud"]
    else:
        raise ValueError("Missing y_true or isFraud column")

    if "y_proba" in df.columns:
        y_proba = df["y_proba"]
    elif "proba" in df.columns:
        y_proba = df["proba"]
    else:
        raise ValueError("Missing y_proba or proba column")

    best_t, best_loss = find_optimal_threshold(
        y_true=y_true,
        y_proba=y_proba,
        cost_fp=COST_FALSE_POSITIVE,
        cost_fn=COST_FALSE_NEGATIVE,
    )
    print(f"Optimal threshold: {best_t:.4f}")
    print(f"Expected loss: {best_loss:.2f}")


if __name__ == "__main__":
    main()
