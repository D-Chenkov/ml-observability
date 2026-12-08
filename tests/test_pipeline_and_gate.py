"""Tests for strict featurization, missing-value tolerance, and Champion-vs-Challenger gate."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch
from ml_obs.ml.pipeline import build_model_pipeline, evaluate_classifier
from ml_obs.ml.trainer import evaluate_promotion_gate


def test_fixed_missing_indicator_keeps_schema_stable_and_handles_nulls() -> None:
    clean_df = generate_churn_batch(n_samples=800, seed=1, regime="baseline")
    drifted_df = generate_churn_batch(n_samples=400, seed=2, regime="drifted")

    pipe = build_model_pipeline("hist_gb", random_state=42)
    pipe.fit(clean_df[FEATURE_COLUMNS], clean_df[TARGET_COLUMN])

    # Must score drifted data containing NaNs without raising
    probs = pipe.predict_proba(drifted_df[FEATURE_COLUMNS])[:, 1]
    assert len(probs) == len(drifted_df)
    assert not np.isnan(probs).any()

    # Transformed width must match regardless of whether training data had missing values
    pipe_drifted = build_model_pipeline("hist_gb", random_state=42)
    pipe_drifted.fit(drifted_df[FEATURE_COLUMNS], drifted_df[TARGET_COLUMN])
    w1 = pipe.named_steps["preprocessor"].transform(clean_df[FEATURE_COLUMNS].head(5)).shape[1]
    w2 = pipe_drifted.named_steps["preprocessor"].transform(drifted_df[FEATURE_COLUMNS].head(5)).shape[1]
    assert w1 == w2


def test_concept_shift_degrades_champion_and_retrained_challenger_wins_gate() -> None:
    base_df = generate_churn_batch(n_samples=2000, seed=42, regime="baseline")
    X_b_tr, X_b_te, y_b_tr, y_b_te = train_test_split(
        base_df[FEATURE_COLUMNS],
        base_df[TARGET_COLUMN],
        test_size=0.25,
        stratify=base_df[TARGET_COLUMN],
        random_state=42,
    )
    champion = build_model_pipeline("hist_gb", random_state=42)
    champion.fit(X_b_tr, y_b_tr)
    base_metrics = evaluate_classifier(champion, X_b_te, y_b_te)
    assert base_metrics["f1"] >= 0.75

    # Drifted production window (chronological split)
    drifted_df = generate_churn_batch(n_samples=1000, seed=202, regime="drifted")
    d_train = drifted_df.iloc[:750]
    d_holdout = drifted_df.iloc[750:]

    champ_on_drift = evaluate_classifier(
        champion, d_holdout[FEATURE_COLUMNS], d_holdout[TARGET_COLUMN]
    )
    challenger = build_model_pipeline("hist_gb", random_state=42)
    challenger.fit(d_train[FEATURE_COLUMNS], d_train[TARGET_COLUMN])
    chal_on_drift = evaluate_classifier(
        challenger, d_holdout[FEATURE_COLUMNS], d_holdout[TARGET_COLUMN]
    )

    # Champion degrades meaningfully; Challenger recovers & passes gate
    assert champ_on_drift["f1"] < base_metrics["f1"] - 0.08
    decision = evaluate_promotion_gate(champ_on_drift, chal_on_drift)
    assert decision.promoted is True, decision.reason
    assert chal_on_drift["f1"] > champ_on_drift["f1"] + 0.05


def test_promotion_gate_rejects_failure_modes() -> None:
    champion = {"f1": 0.78, "pr_auc": 0.84, "p95_latency_ms": 5.0, "predicted_positive_rate": 0.30}

    # 1. Latency regression
    slow = {"f1": 0.88, "pr_auc": 0.90, "p95_latency_ms": 120.0, "predicted_positive_rate": 0.30}
    assert evaluate_promotion_gate(champion, slow, max_p95_latency_ms=50.0).promoted is False

    # 2. Class collapse
    collapsed = {"f1": 0.85, "pr_auc": 0.88, "p95_latency_ms": 4.0, "predicted_positive_rate": 0.005}
    assert evaluate_promotion_gate(champion, collapsed).promoted is False

    # 3. Below absolute F1 floor
    weak_champ = {"f1": 0.50, "pr_auc": 0.55, "p95_latency_ms": 4.0, "predicted_positive_rate": 0.30}
    weak_chal = {"f1": 0.65, "pr_auc": 0.70, "p95_latency_ms": 4.0, "predicted_positive_rate": 0.30}
    assert evaluate_promotion_gate(weak_champ, weak_chal, min_f1_floor=0.72).promoted is False

    # 4. Insufficient F1 lift
    marginal = {"f1": 0.79, "pr_auc": 0.85, "p95_latency_ms": 4.0, "predicted_positive_rate": 0.30}
    assert evaluate_promotion_gate(champion, marginal, min_f1_improvement=0.02).promoted is False

    # 5. PR-AUC regression despite F1 bump
    pr_regressed = {"f1": 0.82, "pr_auc": 0.80, "p95_latency_ms": 4.0, "predicted_positive_rate": 0.30}
    assert evaluate_promotion_gate(champion, pr_regressed).promoted is False

    # 6. Clear winner -> PROMOTED
    winner = {"f1": 0.84, "pr_auc": 0.89, "p95_latency_ms": 4.0, "predicted_positive_rate": 0.32}
    res = evaluate_promotion_gate(champion, winner)
    assert res.promoted is True
