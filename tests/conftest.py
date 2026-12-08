"""Shared hermetic fixtures (isolated SQLite DB + temp local MLflow store)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ml_obs.config import Settings
from ml_obs.db.store import TelemetryStore
from ml_obs.ml.registry import ModelRegistryClient
from ml_obs.ml.trainer import bootstrap_baseline


@pytest.fixture()
def isolated_env(tmp_path: Path) -> dict[str, Any]:
    """Provide an isolated Settings, TelemetryStore, and ModelRegistryClient per test."""
    db_path = tmp_path / "telemetry.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    mlflow_uri = (tmp_path / "mlruns").as_uri()
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        telemetry_db_url=db_url,
        mlflow_tracking_uri=mlflow_uri,
        mlflow_experiment_name="test-telco-churn",
        mlflow_model_name="test-telco-churn-model",
        reports_dir=str(reports_dir),
        monitor_min_rows=50,
        monitor_min_labeled_rows=30,
        retrain_min_labeled_rows=100,
        retrain_cooldown_seconds=60,
    )
    store = TelemetryStore(db_url)
    store.init_schema()
    registry = ModelRegistryClient(
        tracking_uri=mlflow_uri,
        experiment_name=settings.mlflow_experiment_name,
        model_name=settings.mlflow_model_name,
    )
    yield {
        "settings": settings,
        "store": store,
        "registry": registry,
        "reports_dir": reports_dir,
    }
    store.close()


@pytest.fixture()
def bootstrapped_env(isolated_env: dict[str, Any]) -> dict[str, Any]:
    """Provide an isolated environment pre-bootstrapped with v1 @champion and reference data."""
    boot = bootstrap_baseline(
        settings=isolated_env["settings"],
        store=isolated_env["store"],
        registry=isolated_env["registry"],
        n_samples=1500,
        force=True,
    )
    isolated_env["bootstrap"] = boot
    return isolated_env
