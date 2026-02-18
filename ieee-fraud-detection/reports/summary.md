# Model Review Summary

## Metrics (Validation)
- ROC-AUC: 0.8949
- PR-AUC: 0.5244
- Precision@1%: 0.8904
- Optimal threshold (cost-based): 0.0352
- Expected loss (FN=200, FP=10): 256,640

## Threshold-Level Performance (t = 0.0352)
- True positives: 2,200
- False positives: 8,824
- False negatives: 842
- True negatives: 76,715
- Precision at threshold: 0.1996
- Recall at threshold: 0.7232

## Business Interpretation
- Cost ratio (FN:FP) is 20:1, so the chosen threshold prioritizes catching fraud over minimizing false alarms.
- Recall ~0.72 means the model catches ~72% of known fraud in validation at this operating point.
- Precision ~0.20 at threshold implies 1 in 5 flagged transactions are fraud; this is acceptable when the cost of a miss is high but may require ops capacity for review.
- Precision@1% of 0.89 indicates that the highest-risk 1% of transactions are extremely clean for manual review or auto-blocking.

## Drift Findings (Train vs Valid)
- PSI > 0.2 on 17 of 413 numeric features.
- KS > 0.1 on 21 of 413 numeric features.
- This indicates moderate distribution shift; monitor closely and consider retraining triggers if business loss rises.

## Artifacts
- Metrics report: `reports/phase4_metrics.json`
- Threshold eval summary: `reports/phase4_eval_summary.json`
- PR curve: `reports/pr_curve.png`
- Loss curve: `reports/threshold_loss.png`
- Drift report: `reports/phase6_drift_report.json`
