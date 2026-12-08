"""Strict-featurization scikit-learn model pipelines and evaluation utilities.

Follows ml-best-practices:
- Preprocessing pipelines are ALWAYS fit exclusively on training splits.
- Missing values are preserved via explicit binary missingness indicators + imputation
  so upstream ETL nulls never crash inference and can be learned as churn signals.
- Primary evaluation metrics lead with F1 and PR-AUC (average precision) for imbalanced churn.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_obs.data.generator import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERICAL_FEATURES


class FixedMissingIndicator(BaseEstimator, TransformerMixin):
    """Appends deterministic 0/1 missingness indicator columns for every numerical feature.

    Unlike sklearn's dynamic MissingIndicator (which emits 0 columns when training data
    has no nulls), this guarantees a fixed feature matrix across baseline v1 and drifted v2.
    """

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> FixedMissingIndicator:
        self.columns_ = list(self.columns) if self.columns is not None else list(NUMERICAL_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns_)
        indicators = [frame[col].isna().astype(float).to_numpy() for col in self.columns_]
        return np.column_stack(indicators)


def build_model_pipeline(
    model_type: Literal["hist_gb", "logistic"] = "hist_gb",
    random_state: int = 42,
) -> Pipeline:
    """Create an unfitted preprocessing + classifier pipeline."""
    num_imputer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_encoder = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_imputer, NUMERICAL_FEATURES),
            ("num_missing", FixedMissingIndicator(NUMERICAL_FEATURES), NUMERICAL_FEATURES),
            ("cat", cat_encoder, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    if model_type == "logistic":
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=random_state,
        )
    elif model_type == "hist_gb":
        classifier = HistGradientBoostingClassifier(
            max_iter=160,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def evaluate_classifier(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    latency_samples: int = 40,
) -> dict[str, Any]:
    """Compute imbalanced-aware classification metrics and single-row latency smoke stats."""
    X_eval = X[FEATURE_COLUMNS].copy()
    X_eval.columns = list(FEATURE_COLUMNS)
    y_true = np.asarray(y, dtype=int)

    probs = pipeline.predict_proba(X_eval)[:, 1]
    preds = (probs >= 0.5).astype(int)

    has_both_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, probs)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both_classes else 0.0
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()

    # Measure single-row online inference p95 latency
    sample_count = min(latency_samples, len(X_eval))
    latencies_ms: list[float] = []
    for i in range(sample_count):
        row = X_eval.iloc[[i]]
        t0 = time.perf_counter()
        pipeline.predict_proba(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_latency_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    return {
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "positive_rate": float(np.mean(y_true)),
        "predicted_positive_rate": float(np.mean(preds)),
        "p95_latency_ms": p95_latency_ms,
        "confusion_matrix": cm,
        "sample_count": int(len(y_true)),
    }
