"""Evidently AI monitoring HTTP service exposing /metrics, /evaluate, /reference/refresh, and /reports."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

from ml_obs.config import Settings, get_settings
from ml_obs.db.store import TelemetryStore
from ml_obs.monitor.evaluator import evaluate_window
from ml_obs.monitor.metrics import MonitorMetrics

logger = logging.getLogger("ml_obs.monitor")


class ReferenceCache:
    """Thread-safe cache for the active reference baseline DataFrame."""

    def __init__(self, store: TelemetryStore) -> None:
        self._store = store
        self._lock = threading.RLock()
        self._df: pd.DataFrame = pd.DataFrame()
        self._version: int = 0

    def refresh(self) -> tuple[int, int]:
        df, version = self._store.load_reference_dataset()
        with self._lock:
            self._df = df
            self._version = version
        return version, len(df)

    def get(self) -> tuple[pd.DataFrame, int]:
        with self._lock:
            if self._df.empty:
                df, version = self._store.load_reference_dataset()
                self._df = df
                self._version = version
            return self._df.copy(), self._version


def create_app(
    settings: Settings | None = None,
    store: TelemetryStore | None = None,
    prometheus_registry: CollectorRegistry | None = None,
    start_scheduler: bool = True,
) -> FastAPI:
    """Create the Evidently AI monitoring FastAPI application."""
    cfg = settings or get_settings()
    telemetry_store = store or TelemetryStore(cfg.telemetry_db_url)
    metrics = MonitorMetrics(registry=prometheus_registry)
    ref_cache = ReferenceCache(telemetry_store)
    eval_lock = threading.Lock()
    stop_event = threading.Event()
    reports_root = Path(cfg.reports_dir)

    def run_single_evaluation(save_html: bool = True) -> dict[str, Any]:
        with eval_lock:
            ref_df, ref_version = ref_cache.get()
            if ref_df.empty:
                metrics.evaluations_total.labels(status="skipped_no_reference").inc()
                return {"status": "skipped", "reason": "No reference dataset loaded yet"}

            # Match predictions to the active reference model version so a newly promoted
            # model is never polluted by stale pre-retraining predictions!
            current_df = telemetry_store.fetch_recent_predictions(
                limit=cfg.monitor_window_size,
                model_version=ref_version,
            )
            if len(current_df) < cfg.monitor_min_rows:
                metrics.active_reference_version.set(float(ref_version))
                metrics.window_size.set(float(len(current_df)))
                metrics.evaluations_total.labels(status="skipped_insufficient_rows").inc()
                return {
                    "status": "skipped",
                    "reason": (
                        f"Waiting for at least {cfg.monitor_min_rows} predictions for "
                        f"model v{ref_version} (currently {len(current_df)})"
                    ),
                    "model_version": ref_version,
                    "window_size": len(current_df),
                }

            summary = evaluate_window(
                reference_df=ref_df,
                current_df=current_df,
                model_version=ref_version,
                drift_share_threshold=cfg.drift_share_threshold,
                min_labeled_rows=cfg.monitor_min_labeled_rows,
                reports_dir=reports_root,
                max_retained_reports=cfg.max_retained_reports,
                save_html=save_html,
            )
            metrics.update_from_result(summary, timestamp_seconds=time.time())
            metrics.evaluations_total.labels(status="success").inc()

            telemetry_store.log_drift_evaluation(
                {
                    "window_size": summary["window_size"],
                    "labeled_window_size": summary["labeled_window_size"],
                    "model_version": summary["model_version"],
                    "dataset_drift": summary["dataset_drift"],
                    "drift_share": summary["drift_share"],
                    "drifted_columns": summary["drifted_columns"],
                    "total_columns": summary["total_columns"],
                    "prediction_drift_score": summary["prediction_drift_score"],
                    "prediction_drift_detected": summary["prediction_drift_detected"],
                    "missing_values_share": summary["missing_values_share"],
                    "f1_score": summary["f1_score"],
                    "pr_auc": summary["pr_auc"],
                    "roc_auc": summary["roc_auc"],
                    "report_html_path": summary["report_html_path"],
                    "summary_json": summary,
                }
            )
            return {"status": "evaluated", "summary": summary}

    def _scheduler_loop() -> None:
        logger.info("Starting background Evidently monitor loop every %ds", cfg.monitor_interval_seconds)
        while not stop_event.is_set():
            try:
                res = run_single_evaluation(save_html=True)
                if res.get("status") == "evaluated":
                    s = res["summary"]
                    logger.info(
                        "Evidently eval v%d | drift=%s share=%.2f pred_drift=%.3f missing=%.3f f1=%s",
                        s["model_version"],
                        s["dataset_drift"],
                        s["drift_share"],
                        s["prediction_drift_score"],
                        s["missing_values_share"],
                        s["f1_score"],
                    )
            except Exception as exc:
                metrics.evaluations_total.labels(status="error").inc()
                logger.exception("Background Evidently evaluation failed: %s", exc)
            stop_event.wait(cfg.monitor_interval_seconds)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        telemetry_store.init_schema()
        reports_root.mkdir(parents=True, exist_ok=True)
        version, rows = ref_cache.refresh()
        if version > 0:
            metrics.reset_for_new_reference(version)
            logger.info("Loaded reference baseline v%d (%d rows)", version, rows)
        thread: threading.Thread | None = None
        if start_scheduler:
            thread = threading.Thread(target=_scheduler_loop, daemon=True, name="evidently-loop")
            thread.start()
        try:
            yield
        finally:
            stop_event.set()
            if thread is not None:
                thread.join(timeout=5.0)

    app = FastAPI(
        title="Evidently AI Drift Monitoring Service",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.metrics = metrics
    app.state.store = telemetry_store

    @app.post("/evaluate")
    def trigger_evaluation(save_html: bool = True) -> dict[str, Any]:
        return run_single_evaluation(save_html=save_html)

    @app.post("/reference/refresh")
    def refresh_reference() -> dict[str, Any]:
        version, rows = ref_cache.refresh()
        if rows == 0:
            raise HTTPException(status_code=404, detail="No reference dataset found in store")
        metrics.reset_for_new_reference(version)
        logger.info("Refreshed reference baseline to model v%d (%d rows)", version, rows)
        return {"status": "refreshed", "model_version": version, "reference_rows": rows}

    @app.get("/latest")
    def latest_evaluation() -> dict[str, Any]:
        latest = telemetry_store.get_latest_drift_evaluation()
        if not latest:
            return {"status": "no_evaluations_yet"}
        return latest["summary"]

    @app.get("/reports", response_class=HTMLResponse)
    def list_reports() -> str:
        reports_root.mkdir(parents=True, exist_ok=True)
        files = sorted(
            reports_root.glob("drift_report_*.html"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        items = "\n".join(
            f'<li><a href="/reports/{f.name}">{f.name}</a></li>' for f in files
        )
        return (
            "<html><head><title>Evidently Drift Reports</title></head>"
            "<body style='font-family:sans-serif;padding:24px;'>"
            "<h1>Evidently AI Drift Reports</h1>"
            f"<ul>{items or '<li>No reports generated yet.</li>'}</ul>"
            "</body></html>"
        )

    @app.get("/reports/{filename}")
    def get_report(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".html"):
            raise HTTPException(status_code=400, detail="Invalid report filename")
        target = reports_root / filename
        if not target.exists():
            raise HTTPException(status_code=404, detail="Report not found")
        return FileResponse(path=str(target), media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        _, version = ref_cache.get()
        return {
            "status": "ok",
            "reference_version": version,
            "db_ok": telemetry_store.ping(),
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
    return create_app(start_scheduler=True)
