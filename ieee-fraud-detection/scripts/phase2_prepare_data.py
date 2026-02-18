from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from fraud.config import Paths, REQUIRED_TX_COLS, REQUIRED_ID_COLS, TARGET_COL, TIME_COL, SPLIT_RATIOS
from fraud.data_ingest import load_transactions, load_identities, merge_transactions_identities
from fraud.data_validation import validate_transactions, validate_identities
from fraud.data_split import time_based_split


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def main():
    paths = Paths()
    ensure_dir(paths.data_processed)
    ensure_dir(paths.reports)

    tx_df = load_transactions(paths.train_transactions)
    id_df = load_identities(paths.train_identities)

    tx_report = validate_transactions(tx_df, REQUIRED_TX_COLS, TARGET_COL, "TransactionAmt")
    id_report = validate_identities(id_df, REQUIRED_ID_COLS)

    report = {
        "transactions": {
            "ok": tx_report.ok,
            "errors": tx_report.errors,
            "warnings": tx_report.warnings,
            "missingness": tx_report.missingness,
            "rows": int(len(tx_df)),
        },
        "identities": {
            "ok": id_report.ok,
            "errors": id_report.errors,
            "warnings": id_report.warnings,
            "missingness": id_report.missingness,
            "rows": int(len(id_df)),
        },
    }

    report_path = paths.reports / "phase2_data_validation.json"
    report_path.write_text(json.dumps(report, indent=2))

    if not tx_report.ok or not id_report.ok:
        raise SystemExit(f"Validation failed. See {report_path}")

    df = merge_transactions_identities(tx_df, id_df)

    train_df, val_df, test_df = time_based_split(df, TIME_COL, SPLIT_RATIOS)

    train_path = paths.data_processed / "train.csv.gz"
    val_path = paths.data_processed / "valid.csv.gz"
    test_path = paths.data_processed / "test.csv.gz"

    train_df.to_csv(train_path, index=False, compression="gzip")
    val_df.to_csv(val_path, index=False, compression="gzip")
    test_df.to_csv(test_path, index=False, compression="gzip")

    print("Saved:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"  {test_path}")
    print(f"Validation report: {report_path}")


if __name__ == "__main__":
    main()
