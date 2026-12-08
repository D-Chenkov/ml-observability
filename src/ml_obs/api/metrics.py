"""Prometheus metric definitions for the FastAPI inference service."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class ApiMetrics:
    """Isolated Prometheus metrics registry for serving telemetry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests_total = Counter(
            "ml_api_requests_total",
            "Total HTTP requests handled by the ML inference API",
            labelnames=["endpoint", "status_code"],
            registry=self.registry,
        )
        self.prediction_errors_total = Counter(
            "ml_api_prediction_errors_total",
            "Total prediction errors by error category",
            labelnames=["error_type"],
            registry=self.registry,
        )
        self.prediction_latency_seconds = Histogram(
            "ml_prediction_latency_seconds",
            "End-to-end model scoring latency in seconds",
            buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.predictions_total = Counter(
            "ml_predictions_total",
            "Total churn predictions emitted by predicted class and model version",
            labelnames=["predicted_class", "model_version"],
            registry=self.registry,
        )
        self.predicted_churn_probability = Histogram(
            "ml_predicted_churn_probability",
            "Distribution of predicted churn probabilities",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=self.registry,
        )
        self.active_model_version = Gauge(
            "ml_active_model_version",
            "Currently loaded MLflow @champion model version",
            registry=self.registry,
        )
        self.model_reloads_total = Counter(
            "ml_api_model_reloads_total",
            "Total successful zero-downtime model reloads",
            registry=self.registry,
        )
        self.feedback_labels_total = Counter(
            "ml_feedback_labels_total",
            "Total delayed ground-truth labels ingested via /feedback",
            registry=self.registry,
        )
