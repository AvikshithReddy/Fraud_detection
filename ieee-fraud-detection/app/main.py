from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "baseline_hgb.joblib"
FEATURE_COLS_PATH = MODEL_DIR / "feature_columns.json"
FEATURE_MEDIANS_PATH = MODEL_DIR / "feature_medians.json"

app = FastAPI(title="Fraud Detection API", version="0.1.0")


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]]

class PredictResponse(BaseModel):
    predictions: List[float]
    latency_ms: float
    request_id: str
    timestamp: str


def load_assets():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    feature_cols = json.loads(FEATURE_COLS_PATH.read_text())
    feature_medians = json.loads(FEATURE_MEDIANS_PATH.read_text())
    return model, feature_cols, feature_medians


MODEL, FEATURE_COLS, FEATURE_MEDIANS = load_assets()

REQUEST_COUNTER = 0


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def root():
    return {
        "service": "fraud-detection",
        "endpoints": ["/health", "/predict", "/docs", "/redoc"],
    }


@app.post("/predict")
def predict(req: PredictRequest) -> PredictResponse:
    global REQUEST_COUNTER
    REQUEST_COUNTER += 1
    request_id = f"req-{REQUEST_COUNTER:06d}"
    start = time.perf_counter()

    df = pd.DataFrame(req.records)

    # Add missing columns as NaN
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    # Drop extra columns and ensure order
    df = df[FEATURE_COLS]

    # Impute with training medians
    df = df.fillna(FEATURE_MEDIANS)

    proba = MODEL.predict_proba(df)[:, 1]
    latency_ms = (time.perf_counter() - start) * 1000.0
    timestamp = datetime.now(timezone.utc).isoformat()

    # Structured log for CloudWatch pickup later
    log_record = {
        "event": "inference",
        "request_id": request_id,
        "timestamp": timestamp,
        "latency_ms": round(latency_ms, 3),
        "batch_size": len(df),
        "pred_min": float(proba.min()) if len(proba) else None,
        "pred_max": float(proba.max()) if len(proba) else None,
        "pred_mean": float(proba.mean()) if len(proba) else None,
    }
    print(json.dumps(log_record))

    return PredictResponse(
        predictions=proba.tolist(),
        latency_ms=latency_ms,
        request_id=request_id,
        timestamp=timestamp,
    )
