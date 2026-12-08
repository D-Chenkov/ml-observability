"""FastAPI online model serving endpoint with Prometheus telemetry and zero-downtime hot reload."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

from ml_obs.api.metrics import ApiMetrics
from ml_obs.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    FeedbackRequest,
    FeedbackResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from ml_obs.config import Settings, get_settings
from ml_obs.data.generator import FEATURE_COLUMNS
from ml_obs.db.store import TelemetryStore
from ml_obs.ml.registry import LoadedChampion, ModelRegistryClient

logger = logging.getLogger("ml_obs.api")


class ModelHolder:
    """Thread-safe container supporting zero-downtime @champion model hot swaps."""

    def __init__(self, initial: LoadedChampion | None = None) -> None:
        self._lock = threading.RLock()
        self._champion = initial

    def get(self) -> LoadedChampion | None:
        with self._lock:
            return self._champion

    def swap(self, champion: LoadedChampion) -> int:
        with self._lock:
            prev = self._champion.version if self._champion else 0
            self._champion = champion
            return prev


def _load_champion_with_retry(
    registry_client: ModelRegistryClient,
    retries: int = 15,
    delay_seconds: float = 2.0,
) -> LoadedChampion:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return registry_client.load_champion_model()
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Attempt %d/%d loading @champion from MLflow failed: %s",
                attempt,
                retries,
                exc,
            )
            if attempt < retries:
                time.sleep(delay_seconds)
    raise RuntimeError(f"Unable to load @champion model from MLflow: {last_exc}") from last_exc


def create_app(
    settings: Settings | None = None,
    store: TelemetryStore | None = None,
    registry_client: ModelRegistryClient | None = None,
    initial_champion: LoadedChampion | None = None,
    prometheus_registry: CollectorRegistry | None = None,
) -> FastAPI:
    """Factory creating the FastAPI serving application."""
    cfg = settings or get_settings()
    telemetry_store = store or TelemetryStore(cfg.telemetry_db_url)
    reg_client = registry_client or ModelRegistryClient(
        tracking_uri=cfg.mlflow_tracking_uri,
        experiment_name=cfg.mlflow_experiment_name,
        model_name=cfg.mlflow_model_name,
    )
    metrics = ApiMetrics(registry=prometheus_registry)
    holder = ModelHolder(initial=initial_champion)
    if initial_champion is not None:
        metrics.active_model_version.set(initial_champion.version)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        telemetry_store.init_schema()
        if holder.get() is None:
            loaded = _load_champion_with_retry(reg_client)
            holder.swap(loaded)
            metrics.active_model_version.set(loaded.version)
            logger.info("Loaded @champion model version=%d run_id=%s", loaded.version, loaded.run_id)
        yield

    app = FastAPI(
        title="Telco Churn Inference API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.metrics = metrics
    app.state.holder = holder
    app.state.store = telemetry_store

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        metrics.requests_total.labels(endpoint=request.url.path, status_code="422").inc()
        metrics.prediction_errors_total.labels(error_type="validation_error").inc()
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    def _score_items(items: list[PredictRequest]) -> tuple[list[PredictResponse], int]:
        champion = holder.get()
        if champion is None:
            metrics.prediction_errors_total.labels(error_type="model_not_loaded").inc()
            raise HTTPException(status_code=503, detail="Model not loaded yet")

        t0 = time.perf_counter()
        rows = [{col: getattr(item, col) for col in FEATURE_COLUMNS} for item in items]
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)

        try:
            probs = champion.model.predict_proba(df)[:, 1]
        except Exception as exc:
            metrics.prediction_errors_total.labels(error_type="inference_error").inc()
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

        elapsed_s = time.perf_counter() - t0
        per_item_latency_s = elapsed_s / max(1, len(items))
        per_item_latency_ms = per_item_latency_s * 1000.0

        responses: list[PredictResponse] = []
        db_records: list[dict[str, Any]] = []
        version_str = str(champion.version)

        for item, prob in zip(items, probs, strict=True):
            req_id = item.request_id or str(uuid.uuid4())
            prob_f = float(prob)
            pred_i = int(prob_f >= 0.5)

            metrics.prediction_latency_seconds.observe(per_item_latency_s)
            metrics.predicted_churn_probability.observe(prob_f)
            metrics.predictions_total.labels(
                predicted_class=str(pred_i), model_version=version_str
            ).inc()

            responses.append(
                PredictResponse(
                    request_id=req_id,
                    prediction=pred_i,
                    churn_probability=round(prob_f, 6),
                    model_version=champion.version,
                    latency_ms=round(per_item_latency_ms, 3),
                )
            )
            record = {col: getattr(item, col) for col in FEATURE_COLUMNS}
            record.update(
                {
                    "request_id": req_id,
                    "prediction": pred_i,
                    "churn_probability": prob_f,
                    "model_version": champion.version,
                    "batch_tag": item.batch_tag,
                }
            )
            db_records.append(record)

        try:
            telemetry_store.log_predictions(db_records)
        except Exception as exc:
            metrics.prediction_errors_total.labels(error_type="telemetry_write_error").inc()
            logger.exception("Failed to log predictions to telemetry store: %s", exc)

        return responses, champion.version

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        responses, _ = _score_items([request])
        metrics.requests_total.labels(endpoint="/predict", status_code="200").inc()
        return responses[0]

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
        responses, version = _score_items(request.items)
        metrics.requests_total.labels(endpoint="/predict/batch", status_code="200").inc()
        return BatchPredictResponse(
            predictions=responses,
            count=len(responses),
            model_version=version,
        )

    @app.post("/feedback", response_model=FeedbackResponse)
    def ingest_feedback(request: FeedbackRequest) -> FeedbackResponse:
        updated = telemetry_store.update_feedback(
            [item.model_dump() for item in request.items]
        )
        metrics.feedback_labels_total.inc(updated)
        metrics.requests_total.labels(endpoint="/feedback", status_code="200").inc()
        return FeedbackResponse(updated=updated)

    @app.post("/reload-model", response_model=ReloadResponse)
    def reload_model() -> ReloadResponse:
        try:
            new_champion = reg_client.load_champion_model()
        except Exception as exc:
            metrics.requests_total.labels(endpoint="/reload-model", status_code="500").inc()
            raise HTTPException(status_code=500, detail=f"Model reload failed: {exc}") from exc

        prev_version = holder.swap(new_champion)
        metrics.active_model_version.set(new_champion.version)
        metrics.model_reloads_total.inc()
        metrics.requests_total.labels(endpoint="/reload-model", status_code="200").inc()
        logger.info("Hot-reloaded @champion model: v%d -> v%d", prev_version, new_champion.version)
        return ReloadResponse(
            status="reloaded",
            previous_version=prev_version,
            active_version=new_champion.version,
            run_id=new_champion.run_id,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        champ = holder.get()
        return {
            "status": "ok",
            "model_version": champ.version if champ else None,
            "run_id": champ.run_id if champ else None,
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        champ = holder.get()
        db_ok = telemetry_store.ping()
        if champ is None or not db_ok:
            raise HTTPException(
                status_code=503,
                detail={"model_loaded": champ is not None, "db_ok": db_ok},
            )
        return {"status": "ready", "model_version": champ.version, "db_ok": True}

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(
            content=generate_latest(metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    return app


def get_app() -> FastAPI:
    """ASGI entrypoint for uvicorn factory mode."""
    return create_app()
