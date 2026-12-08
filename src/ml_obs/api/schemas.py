"""Pydantic v2 request and response contracts for the Telco Churn serving API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChurnFeatures(BaseModel):
    """Input feature schema matching the 8-feature Telco Churn pipeline.

    Numerical billing columns allow None to test graceful handling and observability
    of upstream ETL missing-value drift without crashing online inference.
    """

    tenure: float = Field(..., ge=0.0, le=120.0, description="Customer tenure in months")
    MonthlyCharges: float | None = Field(
        default=None, ge=0.0, le=500.0, description="Monthly recurring charge in USD"
    )
    TotalCharges: float | None = Field(
        default=None, ge=0.0, le=100000.0, description="Cumulative billed charges in USD"
    )
    SupportTickets: float = Field(
        ..., ge=0.0, le=50.0, description="Number of support tickets in last 90 days"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer", "Credit card"
    ]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaperlessBilling: Literal["Yes", "No"]


class PredictRequest(ChurnFeatures):
    """Single prediction request payload."""

    request_id: str | None = Field(default=None, max_length=64)
    batch_tag: str | None = Field(default=None, max_length=64)


class PredictResponse(BaseModel):
    """Single prediction response payload."""

    request_id: str
    prediction: int
    churn_probability: float
    model_version: int
    latency_ms: float


class BatchPredictRequest(BaseModel):
    """Batch prediction request payload."""

    items: list[PredictRequest] = Field(..., min_length=1, max_length=2000)


class BatchPredictResponse(BaseModel):
    """Batch prediction response payload."""

    predictions: list[PredictResponse]
    count: int
    model_version: int


class FeedbackItem(BaseModel):
    """Delayed ground-truth label tied to a prior prediction request_id."""

    request_id: str = Field(..., min_length=1, max_length=64)
    actual_label: Literal[0, 1]


class FeedbackRequest(BaseModel):
    """Batch delayed ground-truth feedback request."""

    items: list[FeedbackItem] = Field(..., min_length=1, max_length=2000)


class FeedbackResponse(BaseModel):
    """Feedback ingestion acknowledgement."""

    updated: int


class ReloadResponse(BaseModel):
    """Zero-downtime model reload response."""

    status: str
    previous_version: int
    active_version: int
    run_id: str
