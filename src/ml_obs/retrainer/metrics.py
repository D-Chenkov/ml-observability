"""Prometheus metric definitions for the Automated Retrainer Orchestrator."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge


class RetrainerMetrics:
    """Isolated Prometheus metrics registry for automated retraining telemetry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.retrain_runs_total = Counter(
            "ml_retrain_runs_total",
            "Total retraining attempts grouped by outcome",
            labelnames=["outcome"],
            registry=self.registry,
        )
        self.retrain_in_progress = Gauge(
            "ml_retrain_in_progress",
            "1 while a retraining run is actively executing, else 0",
            registry=self.registry,
        )
        self.last_champion_f1 = Gauge(
            "ml_retrain_last_champion_f1",
            "Holdout F1 score of the Champion model during the latest retraining gate",
            registry=self.registry,
        )
        self.last_challenger_f1 = Gauge(
            "ml_retrain_last_challenger_f1",
            "Holdout F1 score of the best Challenger model during the latest retraining gate",
            registry=self.registry,
        )
        self.last_champion_pr_auc = Gauge(
            "ml_retrain_last_champion_pr_auc",
            "Holdout PR-AUC of the Champion model during the latest retraining gate",
            registry=self.registry,
        )
        self.last_challenger_pr_auc = Gauge(
            "ml_retrain_last_challenger_pr_auc",
            "Holdout PR-AUC of the best Challenger model during the latest retraining gate",
            registry=self.registry,
        )
        self.active_model_version = Gauge(
            "ml_retrain_active_model_version",
            "Latest active @champion model version tracked by the retrainer",
            registry=self.registry,
        )
        self.last_success_timestamp = Gauge(
            "ml_retrain_last_success_timestamp_seconds",
            "Unix timestamp of the last successful Challenger promotion",
            registry=self.registry,
        )
