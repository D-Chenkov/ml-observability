"""Deterministic synthetic Telco Customer Churn generator with controllable drift regimes.

Upgrades the Oct 27 Telco Churn schema (6 features -> 8 features) and supports:
- Covariate shift P(X): price increases, shorter tenures, contract & payment surges
- Data quality degradation: upstream billing ETL missing-value injection (NaN)
- Concept / behavioral shift P(Y|X): pricing backlash + billing-glitch churn sensitivity
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

NUMERICAL_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SupportTickets",
]

CATEGORICAL_FEATURES: list[str] = [
    "Contract",
    "PaymentMethod",
    "InternetService",
    "PaperlessBilling",
]

FEATURE_COLUMNS: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "churn"

CONTRACT_TYPES: tuple[str, ...] = ("Month-to-month", "One year", "Two year")
PAYMENT_METHODS: tuple[str, ...] = (
    "Electronic check",
    "Mailed check",
    "Bank transfer",
    "Credit card",
)
INTERNET_SERVICES: tuple[str, ...] = ("DSL", "Fiber optic", "No")
PAPERLESS_OPTIONS: tuple[str, ...] = ("Yes", "No")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_churn_batch(
    n_samples: int,
    seed: int = 42,
    regime: Literal["baseline", "drifted"] = "baseline",
    drift_factor: float | None = None,
    missing_rate: float | None = None,
    concept_shift: float | None = None,
    include_target: bool = True,
) -> pd.DataFrame:
    """Generate a reproducible Telco churn feature + optional label DataFrame.

    Parameters
    ----------
    n_samples:
        Number of rows to generate.
    seed:
        Deterministic RNG seed.
    regime:
        Preset profile. ``"baseline"`` uses zero drift/missingness/concept shift;
        ``"drifted"`` applies strong covariate shift, billing-ETL missingness,
        and behavioral concept shift unless overridden explicitly.
    drift_factor:
        Override covariate shift intensity in ``[0.0, 1.0]``.
    missing_rate:
        Override missing-value injection rate on ``TotalCharges`` (and 0.65x on
        ``MonthlyCharges``) in ``[0.0, 0.5]``.
    concept_shift:
        Override behavioral label-boundary shift intensity in ``[0.0, 1.0]``.
    include_target:
        Whether to include the ground-truth ``churn`` binary column.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    if regime == "baseline":
        eff_drift = 0.0 if drift_factor is None else float(drift_factor)
        eff_missing = 0.0 if missing_rate is None else float(missing_rate)
        eff_concept = 0.0 if concept_shift is None else float(concept_shift)
    elif regime == "drifted":
        eff_drift = 0.85 if drift_factor is None else float(drift_factor)
        eff_missing = 0.12 if missing_rate is None else float(missing_rate)
        eff_concept = 1.0 if concept_shift is None else float(concept_shift)
    else:
        raise ValueError(f"Unsupported regime: {regime!r}")

    rng = np.random.default_rng(seed)

    # 1. Numerical features (with optional covariate shift)
    tenure_mean = max(6.0, 32.0 - (eff_drift * 14.0))
    tenure = np.clip(
        rng.gamma(shape=2.5, scale=tenure_mean / 2.5, size=n_samples),
        1.0,
        72.0,
    ).round()

    monthly_base = 64.0 + (eff_drift * 36.0)
    monthly_raw = np.clip(
        rng.normal(loc=monthly_base, scale=22.0, size=n_samples),
        18.0,
        150.0,
    ).round(2)

    total_raw = np.round(
        tenure * monthly_raw * rng.uniform(0.93, 1.04, size=n_samples),
        2,
    )

    support_lambda = 1.0 + (eff_drift * 2.1)
    support_tickets = np.clip(
        rng.poisson(lam=support_lambda, size=n_samples),
        0,
        12,
    ).astype(float)

    # 2. Categorical features (with optional covariate shift)
    if eff_drift <= 0.0:
        contract_probs = np.array([0.52, 0.26, 0.22])
        payment_probs = np.array([0.32, 0.24, 0.22, 0.22])
        internet_probs = np.array([0.36, 0.42, 0.22])
        paperless_probs = np.array([0.55, 0.45])
    else:
        w = float(np.clip(eff_drift, 0.0, 1.0))
        contract_probs = (1 - w) * np.array([0.52, 0.26, 0.22]) + w * np.array([0.84, 0.11, 0.05])
        payment_probs = (1 - w) * np.array([0.32, 0.24, 0.22, 0.22]) + w * np.array(
            [0.66, 0.14, 0.10, 0.10]
        )
        internet_probs = (1 - w) * np.array([0.36, 0.42, 0.22]) + w * np.array([0.24, 0.64, 0.12])
        paperless_probs = (1 - w) * np.array([0.55, 0.45]) + w * np.array([0.84, 0.16])

    contracts = rng.choice(CONTRACT_TYPES, size=n_samples, p=contract_probs)
    payments = rng.choice(PAYMENT_METHODS, size=n_samples, p=payment_probs)
    internet = rng.choice(INTERNET_SERVICES, size=n_samples, p=internet_probs)
    paperless = rng.choice(PAPERLESS_OPTIONS, size=n_samples, p=paperless_probs)

    # 3. Missing-value injection (upstream billing ETL degradation)
    total_missing_mask = rng.random(n_samples) < eff_missing if eff_missing > 0 else np.zeros(n_samples, dtype=bool)
    monthly_missing_mask = (
        rng.random(n_samples) < (eff_missing * 0.65)
        if eff_missing > 0
        else np.zeros(n_samples, dtype=bool)
    )

    monthly_charges = monthly_raw.astype(float).copy()
    total_charges = total_raw.astype(float).copy()
    monthly_charges[monthly_missing_mask] = np.nan
    total_charges[total_missing_mask] = np.nan

    df = pd.DataFrame(
        {
            "tenure": tenure.astype(float),
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "SupportTickets": support_tickets,
            "Contract": contracts,
            "PaymentMethod": payments,
            "InternetService": internet,
            "PaperlessBilling": paperless,
        }
    )

    if include_target:
        # Baseline structural churn log-odds (~30% churn prevalence, strong SNR so
        # baseline models reach ~0.83-0.88 F1 while keeping realistic boundary stochasticity)
        baseline_score = (
            -1.90
            - 0.058 * tenure
            + 0.036 * (monthly_raw - 62.0)
            + 0.45 * support_tickets
            + 1.30 * (support_tickets >= 3).astype(float)
            + 1.75 * (contracts == "Month-to-month").astype(float)
            - 1.35 * (contracts == "Two year").astype(float)
            + 1.15 * (payments == "Electronic check").astype(float)
            + 1.05 * (internet == "Fiber optic").astype(float)
            - 1.10 * (internet == "No").astype(float)
            + 0.45 * (paperless == "Yes").astype(float)
            + 1.45 * ((contracts == "Month-to-month") & (monthly_raw > 78.0)).astype(float)
        )
        baseline_logit = 2.6 * baseline_score

        # Concept shift: post-price-hike & retention-promo regime rotates the churn boundary
        # so stale Champion v1 suffers real F1 decay (<0.65) while a retrained Challenger
        # learns the updated drivers and recovers cleanly (~0.83+ F1).
        if eff_concept > 0.0:
            shifted_score = (
                -1.35
                + 0.055 * (tenure - 18.0)  # longer-tenure price-hike backlash
                + 0.042 * (monthly_raw - 92.0)  # steeper price elasticity above $92
                + 1.85 * (support_tickets >= 3).astype(float)
                + 2.80 * total_missing_mask.astype(float)  # billing ETL outage drives churn
                + 1.25 * monthly_missing_mask.astype(float)
                - 1.95 * (payments == "Electronic check").astype(float)  # promo credit worked
                - 1.65 * (internet == "Fiber optic").astype(float)  # fiber intro lock-in worked
                + 1.60 * (internet == "DSL").astype(float)  # legacy DSL defection
                + 1.25 * (contracts != "Month-to-month").astype(float)  # contract renewal shock
                - 0.90 * (paperless == "Yes").astype(float)
            )
            w_c = float(np.clip(eff_concept, 0.0, 1.0))
            logit = (1.0 - w_c) * baseline_logit + w_c * (2.6 * shifted_score)
        else:
            logit = baseline_logit

        probs = _sigmoid(logit)
        df[TARGET_COLUMN] = (rng.random(n_samples) < probs).astype(int)

    return df
