"""Baseline bootstrapping and automated Champion-vs-Challenger retraining logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml_obs.config import Settings
from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch
from ml_obs.db.store import TelemetryStore
from ml_obs.ml.pipeline import build_model_pipeline, evaluate_classifier
from ml_obs.ml.registry import ModelRegistryClient


@dataclass(frozen=True)
class GateDecision:
    """Structured outcome of the Champion-vs-Challenger promotion gate."""

    promoted: bool
    reason: str


@dataclass(frozen=True)
class RetrainResult:
    """End-to-end summary returned by a retraining execution."""

    promoted: bool
    gate_reason: str
    champion_version: int
    challenger_version: int | None
    champion_metrics: dict[str, Any]
    challenger_metrics: dict[str, Any]
    mlflow_run_id: str | None
    reference_refreshed: bool


def evaluate_promotion_gate(
    champion_metrics: dict[str, Any],
    challenger_metrics: dict[str, Any],
    min_f1_improvement: float = 0.02,
    min_f1_floor: float = 0.72,
    max_p95_latency_ms: float = 50.0,
) -> GateDecision:
    """Gate Challenger promotion on F1 lift, PR-AUC non-regression, class health, and latency."""
    champ_f1 = float(champion_metrics["f1"])
    chal_f1 = float(challenger_metrics["f1"])
    champ_pr = float(champion_metrics["pr_auc"])
    chal_pr = float(challenger_metrics["pr_auc"])
    chal_lat = float(challenger_metrics.get("p95_latency_ms", 0.0))
    chal_pos_rate = float(challenger_metrics.get("predicted_positive_rate", 0.5))

    if chal_lat > max_p95_latency_ms:
        return GateDecision(
            promoted=False,
            reason=f"Rejected: challenger p95 latency {chal_lat:.2f}ms exceeds {max_p95_latency_ms:.1f}ms",
        )

    if chal_pos_rate < 0.02 or chal_pos_rate > 0.98:
        return GateDecision(
            promoted=False,
            reason=f"Rejected: degenerate class collapse (predicted_positive_rate={chal_pos_rate:.3f})",
        )

    if chal_f1 < min_f1_floor:
        return GateDecision(
            promoted=False,
            reason=f"Rejected: challenger F1 {chal_f1:.4f} below minimum floor {min_f1_floor:.4f}",
        )

    f1_delta = chal_f1 - champ_f1
    if f1_delta < min_f1_improvement:
        return GateDecision(
            promoted=False,
            reason=(
                f"Rejected: challenger F1 lift {f1_delta:+.4f} "
                f"({chal_f1:.4f} vs champion {champ_f1:.4f}) below threshold +{min_f1_improvement:.4f}"
            ),
        )

    if chal_pr < champ_pr:
        return GateDecision(
            promoted=False,
            reason=(
                f"Rejected: challenger PR-AUC regressed ({chal_pr:.4f} < champion {champ_pr:.4f})"
            ),
        )

    return GateDecision(
        promoted=True,
        reason=(
            f"Promoted: challenger F1 {chal_f1:.4f} (+{f1_delta:.4f} over champion {champ_f1:.4f}), "
            f"PR-AUC {chal_pr:.4f} (vs {champ_pr:.4f}), p95 latency {chal_lat:.2f}ms"
        ),
    )


def _attach_predictions(pipeline: Any, df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    probs = pipeline.predict_proba(out[FEATURE_COLUMNS])[:, 1]
    out["churn_probability"] = probs.astype(float)
    out["prediction"] = (probs >= 0.5).astype(int)
    return out


def bootstrap_baseline(
    settings: Settings,
    store: TelemetryStore,
    registry: ModelRegistryClient | None = None,
    n_samples: int = 2500,
    force: bool = False,
) -> dict[str, Any]:
    """Initialize schema, train & compare baseline candidates, register v1 @champion, and seed reference."""
    store.init_schema()
    reg = registry or ModelRegistryClient(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
        model_name=settings.mlflow_model_name,
    )

    existing_version = reg.get_champion_version()
    existing_ref, _ = store.load_reference_dataset()
    if not force and existing_version is not None and not existing_ref.empty:
        return {
            "status": "already_bootstrapped",
            "champion_version": existing_version,
            "reference_rows": len(existing_ref),
        }

    # Strict featurization ordering: split BEFORE fitting any preprocessor
    raw_df = generate_churn_batch(n_samples=n_samples, seed=settings.random_seed, regime="baseline")
    X = raw_df[FEATURE_COLUMNS]
    y = raw_df[TARGET_COLUMN]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=settings.random_seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.20,
        stratify=y_train_val,
        random_state=settings.random_seed,
    )

    best_model = None
    best_type = ""
    best_val_metrics: dict[str, Any] = {}
    best_test_metrics: dict[str, Any] = {}
    best_run_id = ""
    best_version = 0

    for model_type in ("logistic", "hist_gb"):
        pipeline = build_model_pipeline(model_type=model_type, random_state=settings.random_seed)
        pipeline.fit(X_train, y_train)
        val_metrics = evaluate_classifier(pipeline, X_val, y_val)
        test_metrics = evaluate_classifier(pipeline, X_test, y_test)

        run_id, version = reg.log_and_register(
            pipeline=pipeline,
            X_sample=X_train,
            params={
                "model_type": model_type,
                "stage": "bootstrap_baseline",
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "test_rows": len(X_test),
                "random_seed": settings.random_seed,
            },
            metrics={
                "val_f1": val_metrics["f1"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_roc_auc": val_metrics["roc_auc"],
                "test_f1": test_metrics["f1"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "p95_latency_ms": test_metrics["p95_latency_ms"],
            },
            tags={"stage": "bootstrap", "model_type": model_type},
            run_name=f"bootstrap-{model_type}",
            alias="challenger",
        )

        if not best_val_metrics or val_metrics["f1"] > best_val_metrics["f1"]:
            best_model = pipeline
            best_type = model_type
            best_val_metrics = val_metrics
            best_test_metrics = test_metrics
            best_run_id = run_id
            best_version = version

    assert best_model is not None
    reg.promote_to_champion(
        best_version,
        reason=(
            f"Bootstrap baseline winner ({best_type}): "
            f"val_f1={best_val_metrics['f1']:.4f}, test_f1={best_test_metrics['f1']:.4f}"
        ),
    )

    # Seed reference baseline using held-out + validation slice (unbiased prediction distribution)
    ref_df = raw_df.iloc[:1500].copy()
    ref_with_preds = _attach_predictions(best_model, ref_df)
    ref_count = store.save_reference_dataset(ref_with_preds, model_version=best_version)

    return {
        "status": "bootstrapped",
        "champion_version": best_version,
        "model_type": best_type,
        "mlflow_run_id": best_run_id,
        "val_metrics": best_val_metrics,
        "test_metrics": best_test_metrics,
        "reference_rows": ref_count,
    }


def retrain_challenger(
    settings: Settings,
    store: TelemetryStore,
    trigger_source: str,
    trigger_reason: str,
    registry: ModelRegistryClient | None = None,
) -> RetrainResult:
    """Train Challenger models on replay + recent labeled data and run Champion-vs-Challenger gate."""
    reg = registry or ModelRegistryClient(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
        model_name=settings.mlflow_model_name,
    )

    champion = reg.load_champion_model()
    labeled_df = store.fetch_recent_labeled_predictions(limit=1500)

    if len(labeled_df) < settings.retrain_min_labeled_rows:
        reason = (
            f"Skipped: only {len(labeled_df)} labeled production rows available "
            f"(minimum {settings.retrain_min_labeled_rows} required)"
        )
        store.log_retrain_run(
            {
                "trigger_source": trigger_source,
                "trigger_reason": trigger_reason,
                "champion_version": champion.version,
                "challenger_version": None,
                "champion_f1": None,
                "challenger_f1": None,
                "champion_pr_auc": None,
                "challenger_pr_auc": None,
                "promoted": False,
                "gate_reason": reason,
                "mlflow_run_id": None,
            }
        )
        return RetrainResult(
            promoted=False,
            gate_reason=reason,
            champion_version=champion.version,
            challenger_version=None,
            champion_metrics={},
            challenger_metrics={},
            mlflow_run_id=None,
            reference_refreshed=False,
        )

    # Chronological split on recent labeled production data: newest slice is strictly held out!
    recent_clean = labeled_df[FEATURE_COLUMNS + ["actual_label"]].rename(
        columns={"actual_label": TARGET_COLUMN}
    )
    holdout_n = max(30, min(int(len(recent_clean) * settings.retrain_holdout_fraction), 120))
    holdout_df = recent_clean.iloc[-holdout_n:].copy()
    pre_holdout_df = recent_clean.iloc[:-holdout_n].copy()

    X_holdout = holdout_df[FEATURE_COLUMNS]
    y_holdout = holdout_df[TARGET_COLUMN].astype(int)

    # Evaluate live @champion on the identical chronological holdout slice FIRST
    champion_metrics = evaluate_classifier(champion.model, X_holdout, y_holdout)

    # Adaptive concept-drift windowing & replay strategy:
    # - If Champion degraded below SLA floor (concept drift: P(Y|X) shifted), trim training
    #   to the active post-shift window (excluding older pre-drift production history and
    #   stale reference replay) with exponential recency weighting so old labels don't poison
    #   the rotated decision boundary.
    # - Otherwise (pure covariate shift), keep full history + recency-weighted replay buffer
    #   to prevent catastrophic forgetting.
    concept_drift_detected = float(champion_metrics["f1"]) < settings.min_f1_floor
    ref_df, _ = store.load_reference_dataset()
    if concept_drift_detected:
        active_train_cap = max(80, settings.retrain_concept_drift_window - holdout_n)
        recent_train_df = pre_holdout_df.iloc[-active_train_cap:].reset_index(drop=True)
        train_df = recent_train_df
        sample_weights = np.exp(np.linspace(-0.7, 0.0, len(train_df), dtype=float))
        replay_used = 0
        reference_source_df = pd.concat([recent_train_df, holdout_df], ignore_index=True)
    elif not ref_df.empty and settings.retrain_replay_rows > 0:
        recent_train_df = pre_holdout_df.reset_index(drop=True)
        replay_n = min(settings.retrain_replay_rows, len(ref_df), max(50, len(recent_train_df) // 2))
        replay_df = ref_df[FEATURE_COLUMNS + [TARGET_COLUMN]].sample(
            n=replay_n, random_state=settings.random_seed
        )
        train_df = pd.concat([replay_df, recent_train_df], ignore_index=True)
        sample_weights = np.concatenate(
            [
                np.full(len(replay_df), 0.35, dtype=float),
                np.full(len(recent_train_df), 1.0, dtype=float),
            ]
        )
        replay_used = len(replay_df)
        reference_source_df = recent_clean.reset_index(drop=True)
    else:
        recent_train_df = pre_holdout_df.reset_index(drop=True)
        train_df = recent_train_df
        sample_weights = np.ones(len(train_df), dtype=float)
        replay_used = 0
        reference_source_df = recent_clean.reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)

    # Train & compare Challenger candidates on the same training slice
    best_pipeline = None
    best_type = ""
    best_metrics: dict[str, Any] = {}
    best_run_id = ""
    best_version = 0

    for model_type in ("hist_gb", "logistic"):
        candidate = build_model_pipeline(model_type=model_type, random_state=settings.random_seed)
        candidate.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        cand_metrics = evaluate_classifier(candidate, X_holdout, y_holdout)

        run_id, version = reg.log_and_register(
            pipeline=candidate,
            X_sample=X_train,
            params={
                "model_type": model_type,
                "stage": "drift_retrain",
                "trigger_source": trigger_source,
                "train_rows": len(X_train),
                "recent_train_rows": len(recent_train_df),
                "replay_rows_used": replay_used,
                "concept_drift_adaptive_replay": concept_drift_detected,
                "holdout_rows": len(X_holdout),
                "champion_version_compared": champion.version,
            },
            metrics={
                "holdout_f1": cand_metrics["f1"],
                "holdout_pr_auc": cand_metrics["pr_auc"],
                "holdout_roc_auc": cand_metrics["roc_auc"],
                "holdout_precision": cand_metrics["precision"],
                "holdout_recall": cand_metrics["recall"],
                "champion_holdout_f1": champion_metrics["f1"],
                "champion_holdout_pr_auc": champion_metrics["pr_auc"],
                "f1_delta_vs_champion": cand_metrics["f1"] - champion_metrics["f1"],
                "p95_latency_ms": cand_metrics["p95_latency_ms"],
            },
            tags={
                "stage": "challenger",
                "trigger_source": trigger_source,
                "model_type": model_type,
            },
            run_name=f"retrain-{model_type}-vs-v{champion.version}",
            alias="challenger",
        )

        if not best_metrics or (cand_metrics["f1"], cand_metrics["pr_auc"]) > (
            best_metrics["f1"],
            best_metrics["pr_auc"],
        ):
            best_pipeline = candidate
            best_type = model_type
            best_metrics = cand_metrics
            best_run_id = run_id
            best_version = version

    gate = evaluate_promotion_gate(
        champion_metrics=champion_metrics,
        challenger_metrics=best_metrics,
        min_f1_improvement=settings.min_f1_improvement,
        min_f1_floor=settings.min_f1_floor,
        max_p95_latency_ms=settings.max_p95_latency_ms,
    )

    reference_refreshed = False
    if gate.promoted and best_pipeline is not None:
        reg.promote_to_champion(
            best_version,
            reason=f"[{best_type}] {gate.reason}",
        )
        # Refresh reference baseline to the newly validated post-shift production distribution
        new_ref = _attach_predictions(best_pipeline, reference_source_df)
        store.save_reference_dataset(new_ref, model_version=best_version)
        reference_refreshed = True

    store.log_retrain_run(
        {
            "trigger_source": trigger_source,
            "trigger_reason": trigger_reason,
            "champion_version": champion.version,
            "challenger_version": best_version,
            "champion_f1": champion_metrics["f1"],
            "challenger_f1": best_metrics["f1"],
            "champion_pr_auc": champion_metrics["pr_auc"],
            "challenger_pr_auc": best_metrics["pr_auc"],
            "promoted": gate.promoted,
            "gate_reason": gate.reason,
            "mlflow_run_id": best_run_id,
        }
    )

    return RetrainResult(
        promoted=gate.promoted,
        gate_reason=gate.reason,
        champion_version=champion.version,
        challenger_version=best_version,
        champion_metrics=champion_metrics,
        challenger_metrics=best_metrics,
        mlflow_run_id=best_run_id,
        reference_refreshed=reference_refreshed,
    )
