# Operational Runbook — ML Observability & Drift-Triggered Retraining

## 1. Alert Triage Matrix

| Alert Rule | Signal | First Diagnostic Step | Root-Cause Classification | Action |
|---|---|---|---|---|
| `MLDataDriftDetected` | `ml_dataset_drift_share >= 0.50` for 10s | Inspect **Per-Feature Drift Scores** & **Missing Value Share** panels in Grafana + open latest HTML report at `http://localhost:8001/reports`. | **ETL / Upstream Pipeline Bug** if `ml_feature_missing_share` spiked on billing fields (`TotalCharges`, `MonthlyCharges`), OR **Real Covariate Shift** if distributions moved cleanly without nulls. | If ETL bug: page upstream data engineering while `FixedMissingIndicator` protects serving stability. If legitimate distribution shift: verify automated retrainer webhook fired at `GET /status`. |
| `MLModelPerformanceDegraded` | `ml_model_f1_score < 0.72` for 10s | Compare **Dataset Drift Share** vs **Live Window F1 / PR-AUC**. | **Concept Drift ($P(Y\|X)$ shift)** if F1 dropped even with low covariate drift, OR **Combined Shift** if both spiked. | Confirm delayed labels are fresh (`ml_monitor_labeled_window_size >= 30`), verify Challenger passes MLflow promotion gate, and monitor post-rollout F1 recovery. |
| `MLServingHighLatencyP95` | `p95(ml_prediction_latency_seconds) > 0.25s` | Inspect **Prediction Throughput** and **API Request Rate** panels; check Postgres connection health (`GET /ready`). | Serving CPU saturation, oversized batch payload, or telemetry DB write contention. | Scale `ml-api` replicas (K8s HPA) or offload telemetry writes to async queue/batch buffer. |

## 2. Verifying Automated Retraining & Cooldown Protection

1. Inspect retrainer audit log:
   ```bash
   curl http://localhost:8002/status | jq
   ```
2. Check MLflow Tracking UI (`http://localhost:5000`):
   - Compare `champion_holdout_f1` vs `holdout_f1` and `holdout_pr_auc` on the latest `retrain-*` run.
   - Verify the `@champion` alias in **Models -> telco-churn-classifier** points to the promoted version.
3. Why did a webhook return `status: skipped`?
   - `retrainer` enforces an atomic in-flight lock + `ML_OBS_RETRAIN_COOLDOWN_SECONDS` cooldown to prevent alert storms from triggering redundant parallel training jobs.
   - To override cooldown intentionally during an incident:
     ```bash
     curl -X POST http://localhost:8002/retrain/manual \
       -H "Content-Type: application/json" \
       -d '{"reason": "operator_override", "force": true}'
     ```

## 3. Instant Zero-Downtime Rollback Procedure

If a newly promoted model (`vN`) exhibits unexpected production regressions:
1. Reassign the MLflow `@champion` alias back to the previous version (`previous_champion_version` tag is recorded automatically on every promoted version in MLflow Model Registry):
   ```python
   from mlflow.tracking import MlflowClient
   client = MlflowClient("http://localhost:5000")
   client.set_registered_model_alias("telco-churn-classifier", "champion", "1")
   ```
2. Trigger zero-downtime hot-reload on the serving API:
   ```bash
   curl -X POST http://localhost:8000/reload-model
   ```
3. Verify `ml_active_model_version` drops back to `1` on Grafana and `/health` reports `"model_version": 1`.
