from pathlib import Path
import pandas as pd


def load_transactions(path: Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows, low_memory=False)


def load_identities(path: Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows, low_memory=False)


def merge_transactions_identities(tx_df: pd.DataFrame, id_df: pd.DataFrame) -> pd.DataFrame:
    return tx_df.merge(id_df, on="TransactionID", how="left", suffixes=("", "_id"))
