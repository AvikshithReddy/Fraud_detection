# Retraining Policy

## Triggers
- Performance drift: PR-AUC drop > 10% vs baseline on labeled recent data.
- Data drift: PSI > 0.2 on > 10% of key features.
- Business drift: expected loss increases > 15% week-over-week.
- Time-based: monthly retrain if no other trigger fires.

## Process
1. Pull latest labeled data and rebuild features.
2. Train candidate model and evaluate on recent holdout.
3. Compare against current model using expected loss and PR-AUC.
4. Shadow test for 24–72 hours before promotion.
5. Promote if metrics improve or remain within tolerances.

## Rollback
- If post-deploy loss increases > 10% for 48 hours, revert to prior model.
