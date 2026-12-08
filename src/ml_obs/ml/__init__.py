"""ML pipeline, MLflow registry integration, and Champion-vs-Challenger training."""

from ml_obs.ml.pipeline import build_model_pipeline, evaluate_classifier
from ml_obs.ml.registry import ModelRegistryClient
from ml_obs.ml.trainer import (
    GateDecision,
    RetrainResult,
    bootstrap_baseline,
    evaluate_promotion_gate,
    retrain_challenger,
)

__all__ = [
    "GateDecision",
    "ModelRegistryClient",
    "RetrainResult",
    "bootstrap_baseline",
    "build_model_pipeline",
    "evaluate_classifier",
    "evaluate_promotion_gate",
    "retrain_challenger",
]
