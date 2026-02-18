# Project Action Plan — IEEE-CIS Fraud Detection

## Goal
Build an end-to-end fraud detection system with cost-aware modeling, production deployment, and monitoring for drift and performance degradation.

## Scope
- Dataset: IEEE-CIS Fraud Detection (transactions + identities)
- Target: `isFraud`
- Deployment: real-time prediction API
- Monitoring: data drift, prediction drift, latency, error rate

## Phase 1 — Problem Framing
- Define business objective and cost matrix for false positives and false negatives.
- Choose decision unit and operating constraints.
- Decide primary business KPI and secondary ML metrics.

**Deliverables**
- Problem statement with cost matrix and SLA targets.
- Threshold selection policy based on expected value.

## Phase 2 — Data Ingestion and Validation
- Document data schema and join keys.
- Implement schema checks, null ratio checks, and range validation.
- Use time-based split to avoid leakage.

**Deliverables**
- Data contract document.
- Reproducible data split logic.

## Phase 3 — Feature Engineering
- Build entity-level and velocity features.
- Separate online-safe features from offline-only features.
- Add feature store snapshot versioning or hash.

**Deliverables**
- Feature list with definitions and online availability.
- Feature pipeline with versioned outputs.

## Phase 4 — Modeling and Evaluation
- Train baseline model and at least one strong model.
- Address class imbalance with weights or sampling.
- Evaluate with ROC-AUC, PR-AUC, Precision@K, and expected business loss.
- Check calibration and stability.

**Deliverables**
- MLflow runs with parameters, metrics, and artifacts.
- Model report with metric tradeoffs and chosen threshold.

## Phase 5 — Deployment
- Serve a FastAPI prediction endpoint.
- Containerize and deploy.
- Add request validation and inference logging.

**Deliverables**
- API spec and example payloads.
- Deployment artifact and infrastructure notes.

## Phase 6 — Monitoring and Drift Detection
- Track data drift with PSI and KS test.
- Track prediction drift and confidence shift.
- Monitor latency and error rate.
- Define alert thresholds and escalation path.

**Deliverables**
- Monitoring dashboards.
- Alerting policy document.

## Phase 7 — Retraining Strategy
- Define retraining triggers and cadence.
- Add rollback strategy for model regressions.
- Implement shadow testing or canary release.

**Deliverables**
- Retraining policy.
- Model promotion checklist.

## Quality Gates
- Reproducibility with fixed data splits and versioned artifacts.
- No target leakage confirmed with audit notes.
- Clear business impact narrative.

## Project Checklist
1. Problem statement with cost matrix.
2. Data validation and time-based split.
3. Feature pipeline with online-safe subset.
4. Baseline and strong model with MLflow tracking.
5. Deployment with request validation.
6. Monitoring and drift alerts.
7. Retraining and rollback plan.
