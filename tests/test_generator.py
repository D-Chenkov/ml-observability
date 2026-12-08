"""Tests for the deterministic synthetic Telco Churn data & drift generator."""

from __future__ import annotations

import pandas as pd
import pytest

from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch


def test_baseline_reproducibility_and_cleanliness() -> None:
    df1 = generate_churn_batch(n_samples=500, seed=42, regime="baseline")
    df2 = generate_churn_batch(n_samples=500, seed=42, regime="baseline")

    pd.testing.assert_frame_equal(df1, df2)
    assert list(df1.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert df1[FEATURE_COLUMNS].isna().sum().sum() == 0
    churn_rate = df1[TARGET_COLUMN].mean()
    assert 0.15 <= churn_rate <= 0.45


def test_drifted_regime_injects_covariate_and_missingness_shifts() -> None:
    base = generate_churn_batch(n_samples=1000, seed=10, regime="baseline")
    drifted = generate_churn_batch(n_samples=1000, seed=20, regime="drifted")

    # Covariate shift checks
    assert drifted["MonthlyCharges"].mean() > base["MonthlyCharges"].mean() + 20.0
    assert drifted["tenure"].mean() < base["tenure"].mean() - 6.0
    assert (drifted["Contract"] == "Month-to-month").mean() > (
        base["Contract"] == "Month-to-month"
    ).mean() + 0.15
    assert (drifted["PaymentMethod"] == "Electronic check").mean() > (
        base["PaymentMethod"] == "Electronic check"
    ).mean() + 0.15

    # Missingness injection checks
    assert drifted["TotalCharges"].isna().mean() > 0.06
    assert drifted["MonthlyCharges"].isna().mean() > 0.03


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError):
        generate_churn_batch(n_samples=0)
    with pytest.raises(ValueError):
        generate_churn_batch(n_samples=10, regime="unknown")  # type: ignore[arg-type]
