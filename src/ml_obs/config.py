"""Centralized environment-driven configuration for all ML Observability services."""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables with sensible local defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ML_OBS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & MLflow
    telemetry_db_url: str = Field(
        default="sqlite:///./local_telemetry.db",
        validation_alias=AliasChoices("TELEMETRY_DB_URL", "ML_OBS_TELEMETRY_DB_URL"),
    )
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000",
        validation_alias=AliasChoices("MLFLOW_TRACKING_URI", "ML_OBS_MLFLOW_TRACKING_URI"),
    )
    mlflow_experiment_name: str = "telco-churn-observability"
    mlflow_model_name: str = "telco-churn-classifier"

    # Monitoring (Evidently AI)
    monitor_interval_seconds: int = 15
    monitor_window_size: int = 300
    monitor_min_rows: int = 80
    monitor_min_labeled_rows: int = 30
    drift_share_threshold: float = 0.5
    reports_dir: str = "./reports"
    max_retained_reports: int = 20

    # Retraining & Champion-vs-Challenger Gate
    retrain_cooldown_seconds: int = 45
    retrain_min_labeled_rows: int = 120
    retrain_replay_rows: int = 350
    retrain_concept_drift_window: int = 400
    retrain_holdout_fraction: float = 0.25
    min_f1_improvement: float = 0.02
    min_f1_floor: float = 0.72
    max_p95_latency_ms: float = 50.0

    # Inter-service URLs
    api_base_url: str = Field(
        default="http://localhost:8000",
        validation_alias=AliasChoices("API_BASE_URL", "ML_OBS_API_BASE_URL"),
    )
    monitor_base_url: str = Field(
        default="http://localhost:8001",
        validation_alias=AliasChoices("MONITOR_BASE_URL", "ML_OBS_MONITOR_BASE_URL"),
    )
    retrainer_base_url: str = Field(
        default="http://localhost:8002",
        validation_alias=AliasChoices("RETRAINER_BASE_URL", "ML_OBS_RETRAINER_BASE_URL"),
    )

    random_seed: int = 42


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
