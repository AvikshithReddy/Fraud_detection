import json
import os
from io import BytesIO

import boto3
import pandas as pd

from fraud.monitoring import drift_report


s3 = boto3.client("s3")


def _load_csv_from_s3(s3_uri: str) -> pd.DataFrame:
    if not s3_uri.startswith("s3://"):
        raise ValueError("S3 URI must start with s3://")

    _, _, bucket_key = s3_uri.partition("s3://")
    bucket, _, key = bucket_key.partition("/")

    obj = s3.get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read()
    return pd.read_csv(BytesIO(body))


def lambda_handler(event, context):
    """
    Expected event:
    {
      "reference": "s3://bucket/path/train_features.csv.gz",
      "current": "s3://bucket/path/valid_features.csv.gz",
      "bins": 10
    }
    """
    reference = event.get("reference") or os.getenv("DRIFT_REFERENCE")
    current = event.get("current") or os.getenv("DRIFT_CURRENT")
    bins = int(event.get("bins", 10))

    if not reference or not current:
        return {"status": "error", "message": "Missing reference or current S3 path"}

    ref_df = _load_csv_from_s3(reference)
    cur_df = _load_csv_from_s3(current)

    report = drift_report(ref_df, cur_df, bins=bins)

    summary = {
        "psi_gt_0_2": sum(1 for v in report.values() if v["psi"] > 0.2),
        "ks_gt_0_1": sum(1 for v in report.values() if v["ks"] > 0.1),
        "feature_count": len(report),
        "reference": reference,
        "current": current,
    }

    return {
        "status": "ok",
        "summary": summary,
    }
