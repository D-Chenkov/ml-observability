"""Automated Retrainer Webhook service triggered by Grafana Unified Alerting."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from pydantic import BaseModel, Field

from ml_obs.config import Settings, get_settings
from ml_obs.db.store import TelemetryStore
from ml_obs.ml.registry import ModelRegistryClient
from ml_obs.ml.trainer import RetrainResult, retrain_challenger
from ml_obs.retrainer.metrics import RetrainerMetrics

logger = logging.getLogger("ml_obs.retrainer")


class GrafanaAlertWebhook(BaseModel):
    """Subset of Grafana Unified Alerting webhook JSON payload."""

    status: str = Field(default="firing")
    title: str = Field(default="Drift Alert")
    message: str = Field(default="")
    commonLabels: dict[str, Any] = Field(default_factory=dict)
    alerts: list[dict[str, Any]] = Field(default_factory=list)


class ManualRetrainRequest(BaseModel):
    """Operator-triggered manual retraining payload."""

    reason: str = Field(default="manual_operator_trigger")
    force: bool = Field(default=False)


def _default_http_client() -> httpx.Client:
    return httpx.Client(timeout=15.0)


def create_app(
    settings: Settings | None = None,
    store: TelemetryStore | None = None,
    registry_client: ModelRegistryClient | None = None,
    prometheus_registry: CollectorRegistry | None = None,
    http_client_factory: Callable[[], httpx.Client] | None = None,
) -> FastAPI:
    """Create the Retrainer Orchestrator FastAPI application."""
    cfg = settings or get_settings()
    telemetry_store = store or TelemetryStore(cfg.telemetry_db_url)
    reg_client = registry_client or ModelRegistryClient(
        tracking_uri=cfg.mlflow_tracking_uri,
        experiment_name=cfg.mlflow_experiment_name,
        model_name=cfg.mlflow_model_name,
    )
    metrics = RetrainerMetrics(registry=prometheus_registry)
    client_factory = http_client_factory or _default_http_client

    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "in_progress": False,
        "last_finished_monotonic": 0.0,
        "last_result": None,
    }

    def _notify_downstream_reload() -> dict[str, Any]:
        results: dict[str, Any] = {"api_reload": None, "monitor_refresh": None}
        with client_factory() as client:
            try:
                api_resp = client.post(f"{cfg.api_base_url.rstrip('/')}/reload-model")
                api_resp.raise_for_status()
                results["api_reload"] = api_resp.json()
            except Exception as exc:
                logger.exception("Failed to notify FastAPI /reload-model: %s", exc)
                results["api_reload"] = {"error": str(exc)}

            try:
                mon_resp = client.post(f"{cfg.monitor_base_url.rstrip('/')}/reference/refresh")
                mon_resp.raise_for_status()
                results["monitor_refresh"] = mon_resp.json()
            except Exception as exc:
                logger.exception("Failed to notify Monitor /reference/refresh: %s", exc)
                results["monitor_refresh"] = {"error": str(exc)}
        return results

    def _execute_retrain(trigger_source: str, trigger_reason: str) -> dict[str, Any]:
        metrics.retrain_in_progress.set(1.0)
        try:
            result: RetrainResult = retrain_challenger(
                settings=cfg,
                store=telemetry_store,
                trigger_source=trigger_source,
                trigger_reason=trigger_reason,
                registry=reg_client,
            )

            if result.champion_metrics:
                metrics.last_champion_f1.set(float(result.champion_metrics.get("f1", 0.0)))
                metrics.last_champion_pr_auc.set(float(result.champion_metrics.get("pr_auc", 0.0)))
            if result.challenger_metrics:
                metrics.last_challenger_f1.set(float(result.challenger_metrics.get("f1", 0.0)))
                metrics.last_challenger_pr_auc.set(
                    float(result.challenger_metrics.get("pr_auc", 0.0))
                )

            downstream: dict[str, Any] = {}
            if result.promoted:
                outcome = "promoted"
                metrics.retrain_runs_total.labels(outcome=outcome).inc()
                if result.challenger_version is not None:
                    metrics.active_model_version.set(float(result.challenger_version))
                metrics.last_success_timestamp.set(time.time())
                downstream = _notify_downstream_reload()
            elif result.challenger_version is None:
                outcome = "skipped_insufficient_data"
                metrics.retrain_runs_total.labels(outcome=outcome).inc()
            else:
                outcome = "rejected"
                metrics.retrain_runs_total.labels(outcome=outcome).inc()

            summary = {
                "outcome": outcome,
                "promoted": result.promoted,
                "gate_reason": result.gate_reason,
                "champion_version": result.champion_version,
                "challenger_version": result.challenger_version,
                "champion_f1": result.champion_metrics.get("f1"),
                "challenger_f1": result.challenger_metrics.get("f1"),
                "champion_pr_auc": result.champion_metrics.get("pr_auc"),
                "challenger_pr_auc": result.challenger_metrics.get("pr_auc"),
                "mlflow_run_id": result.mlflow_run_id,
                "downstream": downstream,
            }
            logger.info("Retraining finished: %s", summary)
            return summary
        except Exception as exc:
            metrics.retrain_runs_total.labels(outcome="error").inc()
            logger.exception("Retraining run failed: %s", exc)
            return {"outcome": "error", "error": str(exc)}
        finally:
            metrics.retrain_in_progress.set(0.0)
            with state_lock:
                state["in_progress"] = False
                state["last_finished_monotonic"] = time.monotonic()

    def _try_acquire_run(force: bool = False) -> tuple[bool, str]:
        with state_lock:
            if state["in_progress"]:
                return False, "retraining_already_in_progress"
            elapsed = time.monotonic() - state["last_finished_monotonic"]
            if (
                not force
                and state["last_finished_monotonic"] > 0.0
                and elapsed < cfg.retrain_cooldown_seconds
            ):
                remaining = round(cfg.retrain_cooldown_seconds - elapsed, 1)
                return False, f"cooldown_active ({remaining}s remaining)"
            state["in_progress"] = True
            return True, "acquired"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        telemetry_store.init_schema()
        try:
            ver = reg_client.get_champion_version()
            if ver is not None:
                metrics.active_model_version.set(float(ver))
        except Exception:
            pass
        yield

    app = FastAPI(
        title="Automated ML Retrainer Orchestrator",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.metrics = metrics
    app.state.store = telemetry_store

    def _dispatch(
        trigger_source: str,
        trigger_reason: str,
        force: bool,
        sync: bool,
    ) -> dict[str, Any]:
        acquired, lock_reason = _try_acquire_run(force=force)
        if not acquired:
            metrics.retrain_runs_total.labels(outcome="skipped_cooldown").inc()
            return {"status": "skipped", "reason": lock_reason}

        if sync:
            res = _execute_retrain(trigger_source, trigger_reason)
            with state_lock:
                state["last_result"] = res
            return {"status": "completed", "result": res}

        def _bg() -> None:
            res = _execute_retrain(trigger_source, trigger_reason)
            with state_lock:
                state["last_result"] = res

        threading.Thread(target=_bg, daemon=True, name="retrainer-worker").start()
        return {
            "status": "accepted",
            "trigger_source": trigger_source,
            "trigger_reason": trigger_reason,
        }

    @app.post("/webhook/drift-alert", status_code=202)
    def grafana_drift_webhook(
        payload: GrafanaAlertWebhook,
        sync: bool = False,
    ) -> dict[str, Any]:
        if payload.status.lower() != "firing":
            logger.info("Ignoring non-firing Grafana alert status=%s", payload.status)
            return {"status": "ignored", "reason": f"alert status is {payload.status}"}

        alert_name = payload.commonLabels.get("alertname") or payload.title
        reason = f"Grafana alert [{alert_name}]: {payload.message or payload.title}"
        return _dispatch(
            trigger_source="grafana_webhook",
            trigger_reason=reason,
            force=False,
            sync=sync,
        )

    @app.post("/retrain/manual", status_code=202)
    def manual_retrain(
        payload: ManualRetrainRequest | None = None,
        sync: bool = False,
    ) -> dict[str, Any]:
        req = payload or ManualRetrainRequest()
        return _dispatch(
            trigger_source="manual",
            trigger_reason=req.reason,
            force=req.force,
            sync=sync,
        )

    @app.get("/status")
    def status() -> dict[str, Any]:
        with state_lock:
            in_prog = state["in_progress"]
            last_res = state["last_result"]
        return {
            "in_progress": in_prog,
            "last_result": last_res,
            "active_champion_version": reg_client.get_champion_version(),
            "recent_runs": telemetry_store.list_retrain_runs(limit=10),
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "db_ok": telemetry_store.ping(),
            "in_progress": state["in_progress"],
        }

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
