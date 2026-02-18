# Project Action Plan — IEEE-CIS Fraud Detection

## Workflow Plan
1. Phase 1 — Problem Framing: Define business objective, cost matrix, operating constraints, and decision threshold policy. Output: cost assumptions and thresholding logic implemented in code.
2. Phase 2 — Data Ingestion and Validation: Load raw data, enforce schema and quality checks, and create time-based splits. Output: validation report and reproducible train/valid/test files.
3. Phase 3 — Feature Engineering: Build entity and velocity features, separate online-safe features, and version feature outputs. Output: feature pipeline and feature catalog.
4. Phase 4 — Modeling and Evaluation: Train baseline model, optimize threshold on expected loss, and assess calibration. Output: model artifact and metrics report.
5. Phase 5 — Deployment: FastAPI inference service, containerized, with input validation and structured logging. Output: running API and deployment artifact.
6. Phase 6 — Monitoring: Track data drift and prediction drift with alert thresholds. Output: drift report and alerting rules.
7. Phase 7 — Retraining: Define triggers, cadence, and rollback strategy with shadow testing. Output: retraining policy.

## Repo Structure
```
./
  app/
    main.py
  data/
    raw/
    processed/
  docs/
    retraining_policy.md
  models/
  reports/
  scripts/
    phase1_problem_framing.py
    phase2_prepare_data.py
    phase3_build_features.py
    phase4_train_model.py
    phase8_retrain_and_register.py
    phase6_drift_report.py
  src/
    fraud/
      __init__.py
      config.py
      problem_framing.py
      data_ingest.py
      data_validation.py
      data_split.py
      feature_engineering.py
      modeling.py
      monitoring.py
  Dockerfile
  PROJECT_ACTION.md
  requirements.txt
```

## Phase 1–4 Code
- Phase 1: `src/fraud/problem_framing.py` and `scripts/phase1_problem_framing.py`
- Phase 2: `src/fraud/data_ingest.py`, `src/fraud/data_validation.py`, `src/fraud/data_split.py`, and `scripts/phase2_prepare_data.py`
- Phase 3: `src/fraud/feature_engineering.py` and `scripts/phase3_build_features.py`
- Phase 4: `src/fraud/modeling.py` and `scripts/phase4_train_model.py`

## Phase 5–7 Code
- Phase 5: `app/main.py` and `Dockerfile`
- Phase 6: `src/fraud/monitoring.py` and `scripts/phase6_drift_report.py`
- Phase 7: `docs/retraining_policy.md`
## Phase 8 Code
- Phase 8: `scripts/phase8_retrain_and_register.py`

## How To Run (Phase 1–6)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 2: validate + split
PYTHONPATH=src python scripts/phase2_prepare_data.py

# Phase 3: feature engineering
PYTHONPATH=src python scripts/phase3_build_features.py

# Phase 4: train baseline model
PYTHONPATH=src python scripts/phase4_train_model.py

# Phase 6: drift report (train vs valid by default)
PYTHONPATH=src python scripts/phase6_drift_report.py

# Serve API (Phase 5)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
