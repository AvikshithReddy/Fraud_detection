# Fraud Detection MLOps (IEEE-CIS)

End-to-end fraud detection system demonstrating the full ML lifecycle: problem framing, data validation, feature engineering, cost-aware modeling, MLflow tracking, deployment, monitoring, and retraining triggers.

## Project Summary
**Business impact**: The model is optimized for expected business loss with FN >> FP costs, enabling high fraud catch rates while controlling customer friction. Precision@1% (~0.89) supports high-confidence review queues, and the operating threshold is selected by loss minimization.

**Problem framing**: Binary fraud classification with time-based splits to prevent leakage and a cost matrix (FN=200, FP=10). Decision threshold is chosen to minimize expected loss rather than maximize generic metrics.

**Workflow**: Ingest → validate → feature engineering → train → log in MLflow → deploy API → monitor drift/latency/prediction distribution → retrain on triggers → promote if business loss improves.

## Results (Validation)
- ROC-AUC: **0.8949**
- PR-AUC: **0.5244**
- Precision@1%: **0.8904**
- Cost-based threshold: **0.0352**
- Expected loss: **256,640** (FN=200, FP=10)
- Precision @ threshold: **0.1996**
- Recall @ threshold: **0.7232**
- Confusion counts: TP=2200, FP=8824, FN=842, TN=76715

## Drift & Monitoring Snapshot
- PSI > 0.2 on **17 / 413** numeric features
- KS > 0.1 on **21 / 413** numeric features
- API logs structured inference events with latency and prediction distribution

## Repo Structure
```
./
  app/                      # FastAPI inference service
  data/
    raw/                    # Original CSVs
    processed/              # Train/valid/test + features
  docs/                     # Deployment + retraining policies
  infra/                    # AWS templates (ECS/Lambda)
  models/                   # Trained model + feature metadata
  reports/                  # Metrics, plots, drift reports
  scripts/                  # Pipeline steps
  src/fraud/                # Core logic
  Dockerfile
  PROJECT_ACTION.md
  README.md
  requirements.txt
```

## Key Files (What You Need)
- `app/main.py` (inference API + monitoring logs)
- `Dockerfile` (containerization)
- `scripts/phase2_prepare_data.py` (data validation + split)
- `scripts/phase3_build_features.py` (feature engineering + MLflow logging)
- `scripts/phase4_train_model.py` (training + MLflow tracking + registry)
- `scripts/phase4_eval_plots.py` (PR curve + loss curve)
- `scripts/phase6_drift_report.py` (drift report + MLflow logging)
- `scripts/phase8_retrain_and_register.py` (retrain triggers + promotion)
- `infra/ecs_task_def.json`, `infra/lambda_drift.json`, `infra/lambda_handler.py`
- `docs/aws_deployment_guide.md`, `docs/retraining_policy.md`

## Quick Start (Local)
```bash
cd /Users/avikshithreddy/Desktop/Fraud_detection/ieee-fraud-detection
source /Users/avikshithreddy/Desktop/Fraud_detection/.venv/bin/activate
pip install -r requirements.txt
```

## Workflow (Phases)

### Phase 1 — Problem Framing
- Cost matrix and threshold policy in `src/fraud/config.py`

### Phase 2 — Data Ingestion + Validation
```bash
PYTHONPATH=src python scripts/phase2_prepare_data.py
```
Outputs:
- `data/processed/train.csv.gz`
- `data/processed/valid.csv.gz`
- `data/processed/test.csv.gz`
- `reports/phase2_data_validation.json`

### Phase 3 — Feature Engineering
```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
MLFLOW_EXPERIMENT_NAME=fraud-detection \
PYTHONPATH=src python scripts/phase3_build_features.py
```
Outputs:
- `data/processed/*_features.csv.gz`
- `reports/phase3_feature_metadata.json`

### Phase 4 — Modeling + MLflow Tracking
Start MLflow:
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts \
  --host 0.0.0.0 --port 5001
```
Train + track:
```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
MLFLOW_EXPERIMENT_NAME=fraud-detection \
PYTHONPATH=src python scripts/phase4_train_model.py
```
Artifacts logged to MLflow:
- Params, metrics, plots
- Feature importance (`reports/feature_importance.csv`)
- Model version (registered as `fraud-hgb`)


<img width="1710" height="1107" alt="Screenshot 2026-02-17 at 4 18 52 PM" src="https://github.com/user-attachments/assets/ab397d8e-e454-42d6-ade2-5d5d4a06723d" />


### Phase 5 — API Deployment (Local)
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Test:
```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records":[{}]}'
```

### Phase 6 — Drift Monitoring
```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
MLFLOW_EXPERIMENT_NAME=fraud-detection \
PYTHONPATH=src python scripts/phase6_drift_report.py
```
Outputs:
- `reports/phase6_drift_report.json`

### Phase 7 — Retraining Policy
- `docs/retraining_policy.md`

### Phase 8 — Retraining Trigger + Promotion
```bash
PYTHONPATH=src python scripts/phase8_retrain_and_register.py
```
To retrain + auto-promote on triggers:
```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
MLFLOW_EXPERIMENT_NAME=fraud-detection \
PYTHONPATH=src python scripts/phase8_retrain_and_register.py --run-retrain
```

## MLOps Steps Followed
- MLflow experiment tracking for phases 3/4/6
- MLflow model registry for versioned model artifacts
- Dockerized FastAPI service
- Structured inference logs (latency + prediction distribution)
- Drift checks (PSI/KS) with report generation
- Retraining triggers and promotion decision

## MLOps Steps Planned (AWS)
- Push Docker image to ECR
- Deploy API on ECS Fargate
- Schedule drift checks via Lambda + EventBridge
- CloudWatch logs + custom metrics
- Guide: `docs/aws_deployment_guide.md`

## Metrics Artifacts
- `reports/phase4_metrics.json`
- `reports/phase4_eval_summary.json`
- `reports/pr_curve.png`
- `reports/threshold_loss.png`
- `reports/phase6_drift_report.json`

## Notes
- Dataset: IEEE-CIS Fraud Detection
- Designed to be free-tier friendly for MLflow + AWS
