"""SQLAlchemy telemetry store for predictions, delayed feedback, reference baselines, and audits."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    desc,
    func,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine

from ml_obs.data.generator import FEATURE_COLUMNS

metadata = MetaData()

predictions_table = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(64), nullable=False, unique=True, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("tenure", Float, nullable=True),
    Column("MonthlyCharges", Float, nullable=True),
    Column("TotalCharges", Float, nullable=True),
    Column("SupportTickets", Float, nullable=True),
    Column("Contract", String(64), nullable=True),
    Column("PaymentMethod", String(64), nullable=True),
    Column("InternetService", String(64), nullable=True),
    Column("PaperlessBilling", String(16), nullable=True),
    Column("prediction", Integer, nullable=False),
    Column("churn_probability", Float, nullable=False),
    Column("model_version", Integer, nullable=False, index=True),
    Column("actual_label", Integer, nullable=True, index=True),
    Column("labeled_at", DateTime(timezone=True), nullable=True),
    Column("batch_tag", String(64), nullable=True, index=True),
)

reference_rows_table = Table(
    "reference_rows",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model_version", Integer, nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("tenure", Float, nullable=True),
    Column("MonthlyCharges", Float, nullable=True),
    Column("TotalCharges", Float, nullable=True),
    Column("SupportTickets", Float, nullable=True),
    Column("Contract", String(64), nullable=True),
    Column("PaymentMethod", String(64), nullable=True),
    Column("InternetService", String(64), nullable=True),
    Column("PaperlessBilling", String(16), nullable=True),
    Column("churn", Integer, nullable=False),
    Column("prediction", Integer, nullable=False),
    Column("churn_probability", Float, nullable=False),
)

drift_evaluations_table = Table(
    "drift_evaluations",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("evaluated_at", DateTime(timezone=True), nullable=False, index=True),
    Column("window_size", Integer, nullable=False),
    Column("labeled_window_size", Integer, nullable=False, default=0),
    Column("model_version", Integer, nullable=False),
    Column("dataset_drift", Boolean, nullable=False),
    Column("drift_share", Float, nullable=False),
    Column("drifted_columns", Integer, nullable=False),
    Column("total_columns", Integer, nullable=False),
    Column("prediction_drift_score", Float, nullable=False),
    Column("prediction_drift_detected", Boolean, nullable=False),
    Column("missing_values_share", Float, nullable=False),
    Column("f1_score", Float, nullable=True),
    Column("pr_auc", Float, nullable=True),
    Column("roc_auc", Float, nullable=True),
    Column("report_html_path", String(512), nullable=True),
    Column("summary_json", Text, nullable=False),
)

retrain_runs_table = Table(
    "retrain_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("triggered_at", DateTime(timezone=True), nullable=False, index=True),
    Column("trigger_source", String(64), nullable=False),
    Column("trigger_reason", Text, nullable=False),
    Column("champion_version", Integer, nullable=False),
    Column("challenger_version", Integer, nullable=True),
    Column("champion_f1", Float, nullable=True),
    Column("challenger_f1", Float, nullable=True),
    Column("champion_pr_auc", Float, nullable=True),
    Column("challenger_pr_auc", Float, nullable=True),
    Column("promoted", Boolean, nullable=False),
    Column("gate_reason", Text, nullable=False),
    Column("mlflow_run_id", String(128), nullable=True),
)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    return str(val)


class TelemetryStore:
    """Thread-safe repository wrapping the telemetry database."""

    def __init__(self, db_url: str) -> None:
        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(
            db_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )

    def init_schema(self) -> None:
        """Create all telemetry tables idempotently."""
        metadata.create_all(self.engine)

    def close(self) -> None:
        """Dispose underlying SQLAlchemy connection pool cleanly."""
        self.engine.dispose()

    def ping(self) -> bool:
        """Return True if database connection is healthy."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def save_reference_dataset(self, df: pd.DataFrame, model_version: int) -> int:
        """Atomically replace the active reference dataset for a model version."""
        now = datetime.now(UTC)
        rows = []
        for rec in df.to_dict(orient="records"):
            rows.append(
                {
                    "model_version": int(model_version),
                    "created_at": now,
                    "tenure": _clean_float(rec.get("tenure")),
                    "MonthlyCharges": _clean_float(rec.get("MonthlyCharges")),
                    "TotalCharges": _clean_float(rec.get("TotalCharges")),
                    "SupportTickets": _clean_float(rec.get("SupportTickets")),
                    "Contract": _clean_str(rec.get("Contract")),
                    "PaymentMethod": _clean_str(rec.get("PaymentMethod")),
                    "InternetService": _clean_str(rec.get("InternetService")),
                    "PaperlessBilling": _clean_str(rec.get("PaperlessBilling")),
                    "churn": int(rec["churn"]),
                    "prediction": int(rec["prediction"]),
                    "churn_probability": float(rec["churn_probability"]),
                }
            )

        with self.engine.begin() as conn:
            conn.execute(delete(reference_rows_table))
            if rows:
                conn.execute(reference_rows_table.insert(), rows)
        return len(rows)

    def load_reference_dataset(self) -> tuple[pd.DataFrame, int]:
        """Load the currently active reference dataset and its model version."""
        with self.engine.connect() as conn:
            result = conn.execute(select(reference_rows_table)).mappings().all()

        if not result:
            return pd.DataFrame(), 0

        df = pd.DataFrame([{str(k): v for k, v in r.items()} for r in result])
        model_version = int(df["model_version"].iloc[0])
        cols = FEATURE_COLUMNS + ["churn", "prediction", "churn_probability"]
        out = df[cols].copy()
        out.columns = list(cols)
        return out, model_version

    def log_predictions(self, records: list[dict[str, Any]]) -> int:
        """Persist one or more scored inference events."""
        if not records:
            return 0
        now = datetime.now(UTC)
        payload = []
        for rec in records:
            payload.append(
                {
                    "request_id": str(rec["request_id"]),
                    "created_at": rec.get("created_at") or now,
                    "tenure": _clean_float(rec.get("tenure")),
                    "MonthlyCharges": _clean_float(rec.get("MonthlyCharges")),
                    "TotalCharges": _clean_float(rec.get("TotalCharges")),
                    "SupportTickets": _clean_float(rec.get("SupportTickets")),
                    "Contract": _clean_str(rec.get("Contract")),
                    "PaymentMethod": _clean_str(rec.get("PaymentMethod")),
                    "InternetService": _clean_str(rec.get("InternetService")),
                    "PaperlessBilling": _clean_str(rec.get("PaperlessBilling")),
                    "prediction": int(rec["prediction"]),
                    "churn_probability": float(rec["churn_probability"]),
                    "model_version": int(rec["model_version"]),
                    "actual_label": (
                        int(rec["actual_label"]) if rec.get("actual_label") is not None else None
                    ),
                    "labeled_at": rec.get("labeled_at"),
                    "batch_tag": rec.get("batch_tag"),
                }
            )

        with self.engine.begin() as conn:
            conn.execute(predictions_table.insert(), payload)
        return len(payload)

    def update_feedback(self, feedback_items: list[dict[str, Any]]) -> int:
        """Attach delayed ground-truth labels to previously logged prediction rows."""
        if not feedback_items:
            return 0
        now = datetime.now(UTC)
        updated = 0
        with self.engine.begin() as conn:
            for item in feedback_items:
                res = conn.execute(
                    update(predictions_table)
                    .where(predictions_table.c.request_id == str(item["request_id"]))
                    .values(actual_label=int(item["actual_label"]), labeled_at=now)
                )
                updated += res.rowcount or 0
        return updated

    def count_predictions(self, model_version: int | None = None) -> int:
        """Return count of stored prediction rows (optionally filtered by model version)."""
        stmt = select(func.count()).select_from(predictions_table)
        if model_version is not None:
            stmt = stmt.where(predictions_table.c.model_version == int(model_version))
        with self.engine.connect() as conn:
            return int(conn.execute(stmt).scalar_one())

    def fetch_recent_predictions(
        self,
        limit: int = 300,
        model_version: int | None = None,
    ) -> pd.DataFrame:
        """Fetch the most recent N predictions ordered chronologically (oldest -> newest)."""
        stmt = select(predictions_table)
        if model_version is not None:
            stmt = stmt.where(predictions_table.c.model_version == int(model_version))
        stmt = stmt.order_by(desc(predictions_table.c.id)).limit(int(limit))

        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([{str(k): v for k, v in r.items()} for r in reversed(rows)])
        df.columns = [str(c) for c in df.columns]
        return df

    def fetch_recent_labeled_predictions(self, limit: int = 1000) -> pd.DataFrame:
        """Fetch recent predictions that have received delayed ground-truth labels."""
        stmt = (
            select(predictions_table)
            .where(predictions_table.c.actual_label.is_not(None))
            .order_by(desc(predictions_table.c.id))
            .limit(int(limit))
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([{str(k): v for k, v in r.items()} for r in reversed(rows)])
        df.columns = [str(c) for c in df.columns]
        return df

    def log_drift_evaluation(self, record: dict[str, Any]) -> int:
        """Persist a completed Evidently evaluation summary."""
        now = datetime.now(UTC)
        summary_str = (
            record["summary_json"]
            if isinstance(record["summary_json"], str)
            else json.dumps(record["summary_json"])
        )
        row = {
            "evaluated_at": record.get("evaluated_at") or now,
            "window_size": int(record["window_size"]),
            "labeled_window_size": int(record.get("labeled_window_size", 0)),
            "model_version": int(record["model_version"]),
            "dataset_drift": bool(record["dataset_drift"]),
            "drift_share": float(record["drift_share"]),
            "drifted_columns": int(record["drifted_columns"]),
            "total_columns": int(record["total_columns"]),
            "prediction_drift_score": float(record["prediction_drift_score"]),
            "prediction_drift_detected": bool(record["prediction_drift_detected"]),
            "missing_values_share": float(record["missing_values_share"]),
            "f1_score": _clean_float(record.get("f1_score")),
            "pr_auc": _clean_float(record.get("pr_auc")),
            "roc_auc": _clean_float(record.get("roc_auc")),
            "report_html_path": record.get("report_html_path"),
            "summary_json": summary_str,
        }
        with self.engine.begin() as conn:
            res = conn.execute(drift_evaluations_table.insert().values(**row))
            return int(res.inserted_primary_key[0])

    def get_latest_drift_evaluation(self) -> dict[str, Any] | None:
        """Return the latest drift evaluation record."""
        stmt = (
            select(drift_evaluations_table)
            .order_by(desc(drift_evaluations_table.c.id))
            .limit(1)
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt).mappings().first()
        if not row:
            return None
        out = dict(row)
        out["summary"] = json.loads(out["summary_json"])
        return out

    def log_retrain_run(self, record: dict[str, Any]) -> int:
        """Persist a Champion-vs-Challenger retraining audit record."""
        now = datetime.now(UTC)
        row = {
            "triggered_at": record.get("triggered_at") or now,
            "trigger_source": str(record["trigger_source"]),
            "trigger_reason": str(record["trigger_reason"]),
            "champion_version": int(record["champion_version"]),
            "challenger_version": (
                int(record["challenger_version"])
                if record.get("challenger_version") is not None
                else None
            ),
            "champion_f1": _clean_float(record.get("champion_f1")),
            "challenger_f1": _clean_float(record.get("challenger_f1")),
            "champion_pr_auc": _clean_float(record.get("champion_pr_auc")),
            "challenger_pr_auc": _clean_float(record.get("challenger_pr_auc")),
            "promoted": bool(record["promoted"]),
            "gate_reason": str(record["gate_reason"]),
            "mlflow_run_id": record.get("mlflow_run_id"),
        }
        with self.engine.begin() as conn:
            res = conn.execute(retrain_runs_table.insert().values(**row))
            return int(res.inserted_primary_key[0])

    def list_retrain_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent retraining audit entries."""
        stmt = select(retrain_runs_table).order_by(desc(retrain_runs_table.c.id)).limit(int(limit))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [dict(r) for r in rows]
