from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    base_dir: Path = BASE_DIR
    data_raw: Path = BASE_DIR / "data" / "raw"
    data_processed: Path = BASE_DIR / "data" / "processed"
    reports: Path = BASE_DIR / "reports"

    train_transactions: Path = data_raw / "train_transaction.csv"
    train_identities: Path = data_raw / "train_identity.csv"
    test_transactions: Path = data_raw / "test_transaction.csv"
    test_identities: Path = data_raw / "test_identity.csv"


REQUIRED_TX_COLS = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt"]
REQUIRED_ID_COLS = ["TransactionID"]

TIME_COL = "TransactionDT"
TARGET_COL = "isFraud"
ID_COL = "TransactionID"

SPLIT_RATIOS = (0.7, 0.15, 0.15)
RANDOM_SEED = 42

# Phase 3: feature engineering configuration
ENTITY_KEY_COLS = ["card1", "card2"]
TARGET_ENCODING_COLS = ["P_emaildomain", "R_emaildomain"]

# Phase 1: cost assumptions (edit to match business reality)
# Baseline assumption: missing a fraud is ~20x costlier than a false alarm.
COST_FALSE_NEGATIVE = 200.0  # missed fraud
COST_FALSE_POSITIVE = 10.0   # customer friction / ops review
