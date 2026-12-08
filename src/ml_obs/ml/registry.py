"""MLflow Tracking & Model Registry client managing @champion and @challenger aliases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from ml_obs.data.generator import FEATURE_COLUMNS


@dataclass(frozen=True)
class LoadedChampion:
    """In-memory handle for the active serving model loaded from MLflow."""

    model: Pipeline
    version: int
    run_id: str


class ModelRegistryClient:
    """Thin wrapper over MLflow Tracking and Model Registry alias operations."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        model_name: str,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.model_name = model_name
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)

    def ensure_experiment(self) -> str:
        """Ensure the MLflow experiment exists and return its ID."""
        mlflow.set_tracking_uri(self.tracking_uri)
        exp = self.client.get_experiment_by_name(self.experiment_name)
        if exp is None:
            return self.client.create_experiment(self.experiment_name)
        return exp.experiment_id

    def log_and_register(
        self,
        pipeline: Pipeline,
        X_sample: pd.DataFrame,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
        run_name: str,
        alias: str | None = None,
    ) -> tuple[str, int]:
        """Log a candidate model run to MLflow, register a new version, and optionally set an alias."""
        mlflow.set_tracking_uri(self.tracking_uri)
        exp_id = self.ensure_experiment()

        sample_df = X_sample[FEATURE_COLUMNS].head(5).copy()
        signature = infer_signature(sample_df, pipeline.predict_proba(sample_df))

        with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
            mlflow.log_params(params)
            scalar_metrics = {
                k: float(v) for k, v in metrics.items() if isinstance(v, int | float)
            }
            mlflow.log_metrics(scalar_metrics)
            mlflow.set_tags(tags)

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                input_example=sample_df,
                registered_model_name=self.model_name,
            )
            run_id = run.info.run_id
            version = int(model_info.registered_model_version)

        if alias:
            self.client.set_registered_model_alias(self.model_name, alias, str(version))

        return run_id, version

    def promote_to_champion(self, version: int, reason: str = "") -> None:
        """Atomically point the @champion alias to the specified registered model version."""
        mlflow.set_tracking_uri(self.tracking_uri)
        prev_version = self.get_champion_version()
        self.client.set_registered_model_alias(self.model_name, "champion", str(version))
        self.client.set_model_version_tag(
            self.model_name, str(version), "promotion_reason", reason[:250]
        )
        if prev_version is not None and prev_version != version:
            self.client.set_model_version_tag(
                self.model_name,
                str(version),
                "previous_champion_version",
                str(prev_version),
            )

    def get_champion_version(self) -> int | None:
        """Return the integer version currently aliased as @champion, or None if unset."""
        mlflow.set_tracking_uri(self.tracking_uri)
        try:
            mv = self.client.get_model_version_by_alias(self.model_name, "champion")
            return int(mv.version)
        except Exception:
            return None

    def load_champion_model(self) -> LoadedChampion:
        """Load the registered @champion sklearn pipeline from MLflow."""
        mlflow.set_tracking_uri(self.tracking_uri)
        mv = self.client.get_model_version_by_alias(self.model_name, "champion")
        model_uri = f"models:/{self.model_name}@champion"
        model = mlflow.sklearn.load_model(model_uri)
        return LoadedChampion(model=model, version=int(mv.version), run_id=str(mv.run_id))
