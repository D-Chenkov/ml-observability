"""Prometheus metric definitions for the Evidently AI monitoring service."""

from __future__ import annotations

from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge


class MonitorMetrics:
    """Isolated Prometheus metrics registry for ML drift, data quality, and model performance."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        # Dataset-level drift
        self.dataset_drift_detected = Gauge(
            "ml_dataset_drift_detected",
            "1 if Evidently detected dataset-level covariate drift, else 0",
            registry=self.registry,
        )
        self.dataset_drift_share = Gauge(
            "ml_dataset_drift_share",
            "Fraction of monitored features currently exhibiting statistically significant drift (0..1)",
            registry=self.registry,
        )
        self.drifted_columns_count = Gauge(
            "ml_drifted_columns_count",
            "Number of monitored features currently flagged as drifted",
            registry=self.registry,
        )

        # Prediction drift & proxy metrics (available without labels)
        self.prediction_drift_score = Gauge(
            "ml_prediction_drift_score",
            "Statistical drift distance/score on predicted churn_probability",
            registry=self.registry,
        )
        self.prediction_drift_detected = Gauge(
            "ml_prediction_drift_detected",
            "1 if prediction distribution drifted significantly from reference, else 0",
            registry=self.registry,
        )
        self.mean_predicted_churn_rate = Gauge(
            "ml_mean_predicted_churn_rate",
            "Mean predicted churn probability in the current production window (unsupervised proxy)",
            registry=self.registry,
        )

        # Data quality / missingness
        self.missing_values_share = Gauge(
            "ml_missing_values_share",
            "Overall share of missing/NULL feature values in current production window (0..1)",
            registry=self.registry,
        )
        self.feature_missing_share = Gauge(
            "ml_feature_missing_share",
            "Share of missing/NULL values for a specific feature (0..1)",
            labelnames=["feature"],
            registry=self.registry,
        )

        # Per-feature drift
        self.feature_drift_score = Gauge(
            "ml_feature_drift_score",
            "Per-feature drift score (Wasserstein distance for numerical, Jensen-Shannon for categorical)",
            labelnames=["feature", "stattest"],
            registry=self.registry,
        )
        self.feature_drift_detected = Gauge(
            "ml_feature_drift_detected",
            "1 if this feature is currently flagged as drifted, else 0",
            labelnames=["feature"],
            registry=self.registry,
        )

        # Delayed ground-truth classification performance
        self.model_f1_score = Gauge(
            "ml_model_f1_score",
            "Live production F1 score computed on delayed ground-truth labeled window",
            registry=self.registry,
        )
        self.model_pr_auc = Gauge(
            "ml_model_pr_auc",
            "Live production PR-AUC (average precision) computed on labeled window",
            registry=self.registry,
        )
        self.model_roc_auc = Gauge(
            "ml_model_roc_auc",
            "Live production ROC-AUC computed on labeled window",
            registry=self.registry,
        )

        # Monitor operational metadata
        self.window_size = Gauge(
            "ml_monitor_window_size",
            "Row count in the most recent evaluated production window",
            registry=self.registry,
        )
        self.labeled_window_size = Gauge(
            "ml_monitor_labeled_window_size",
            "Number of rows with delayed ground-truth labels in the evaluated window",
            registry=self.registry,
        )
        self.active_reference_version = Gauge(
            "ml_monitor_active_reference_version",
            "Model version associated with the active reference baseline",
            registry=self.registry,
        )
        self.evaluations_total = Counter(
            "ml_monitor_evaluations_total",
            "Total Evidently drift evaluation runs",
            labelnames=["status"],
            registry=self.registry,
        )
        self.last_evaluation_timestamp = Gauge(
            "ml_monitor_last_evaluation_timestamp_seconds",
            "Unix timestamp of the last completed drift evaluation",
            registry=self.registry,
        )

    def update_from_result(self, result: dict[str, Any], timestamp_seconds: float) -> None:
        """Publish structured Evidently evaluation telemetry to Prometheus gauges."""
        self.dataset_drift_detected.set(1.0 if result["dataset_drift"] else 0.0)
        self.dataset_drift_share.set(float(result["drift_share"]))
        self.drifted_columns_count.set(float(result["drifted_columns"]))

        self.prediction_drift_score.set(float(result["prediction_drift_score"]))
        self.prediction_drift_detected.set(1.0 if result["prediction_drift_detected"] else 0.0)
        self.mean_predicted_churn_rate.set(float(result["mean_predicted_churn_rate"]))

        self.missing_values_share.set(float(result["missing_values_share"]))
        for feat, miss_share in result.get("feature_missing_share", {}).items():
            self.feature_missing_share.labels(feature=feat).set(float(miss_share))

        for feat, info in result.get("features", {}).items():
            self.feature_drift_score.labels(
                feature=feat, stattest=str(info["stattest"])
            ).set(float(info["drift_score"]))
            self.feature_drift_detected.labels(feature=feat).set(
                1.0 if info["drift_detected"] else 0.0
            )

        if result.get("f1_score") is not None:
            self.model_f1_score.set(float(result["f1_score"]))
        if result.get("pr_auc") is not None:
            self.model_pr_auc.set(float(result["pr_auc"]))
        if result.get("roc_auc") is not None:
            self.model_roc_auc.set(float(result["roc_auc"]))

        self.window_size.set(float(result["window_size"]))
        self.labeled_window_size.set(float(result["labeled_window_size"]))
        self.active_reference_version.set(float(result["model_version"]))
        self.last_evaluation_timestamp.set(float(timestamp_seconds))

    def reset_for_new_reference(self, new_version: int) -> None:
        """Reset drift alert indicators cleanly when a newly promoted model refreshes baseline."""
        self.dataset_drift_detected.set(0.0)
        self.dataset_drift_share.set(0.0)
        self.drifted_columns_count.set(0.0)
        self.prediction_drift_score.set(0.0)
        self.prediction_drift_detected.set(0.0)
        self.missing_values_share.set(0.0)
        self.active_reference_version.set(float(new_version))
