"""Synthetic Telco Churn data and controlled drift injection engine."""

from ml_obs.data.generator import (
    CATEGORICAL_FEATURES,
    CONTRACT_TYPES,
    FEATURE_COLUMNS,
    INTERNET_SERVICES,
    NUMERICAL_FEATURES,
    PAPERLESS_OPTIONS,
    PAYMENT_METHODS,
    TARGET_COLUMN,
    generate_churn_batch,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "CONTRACT_TYPES",
    "FEATURE_COLUMNS",
    "INTERNET_SERVICES",
    "NUMERICAL_FEATURES",
    "PAPERLESS_OPTIONS",
    "PAYMENT_METHODS",
    "TARGET_COLUMN",
    "generate_churn_batch",
]
