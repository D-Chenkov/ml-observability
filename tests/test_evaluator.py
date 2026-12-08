"""Tests for Evidently AI drift evaluator and Monitor HTTP service."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi.testclient import TestClient

from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch
from ml_obs.monitor.evaluator import evaluate_window
from ml_obs.monitor.main import create_app


def _score_into_df(model: Any, df: Any, model_version: int) -> Any:
    scored = df.copy()
    probs = model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    scored["churn_probability"] = probs
    scored["prediction"] = (probs >= 0.5).astype(int)
    scored["actual_label"] = scored[TARGET_COLUMN]
    scored["model_version"] = model_version
    return scored


def test_evidently_detects_healthy_vs_drifted_windows(bootstrapped_env: dict[str, Any]) -> None:
    store = bootstrapped_env["store"]
    registry = bootstrapped_env["registry"]
    reports_dir = bootstrapped_env["reports_dir"]

    champion = registry.load_champion_model()
    ref_df, ref_version = store.load_reference_dataset()

    healthy_df = _score_into_df(
        champion.model,
        generate_churn_batch(n_samples=300, seed=101, regime="baseline"),
        ref_version,
    )
    drifted_df = _score_into_df(
        champion.model,
        generate_churn_batch(n_samples=300, seed=202, regime="drifted"),
        ref_version,
    )

    healthy_res = evaluate_window(
        reference_df=ref_df,
        current_df=healthy_df,
        model_version=ref_version,
        reports_dir=reports_dir,
        save_html=False,
    )
    assert healthy_res["dataset_drift"] is False
    assert healthy_res["drift_share"] < 0.5
    assert healthy_res["missing_values_share"] == 0.0
    assert healthy_res["f1_score"] is not None and healthy_res["f1_score"] >= 0.72

    drifted_res = evaluate_window(
        reference_df=ref_df,
        current_df=drifted_df,
        model_version=ref_version,
        reports_dir=reports_dir,
        save_html=True,
    )
    assert drifted_res["dataset_drift"] is True
    assert drifted_res["drift_share"] >= 0.5
    assert drifted_res["missing_values_share"] > 0.01
    assert drifted_res["f1_score"] is not None
    assert drifted_res["f1_score"] < healthy_res["f1_score"]
    assert drifted_res["report_html_path"] is not None
    assert (reports_dir / drifted_res["report_html_path"]).exists()
    assert (reports_dir / "latest_drift_summary.json").exists()


def test_monitor_service_endpoints_and_prometheus_export(bootstrapped_env: dict[str, Any]) -> None:
    settings = bootstrapped_env["settings"]
    store = bootstrapped_env["store"]
    registry = bootstrapped_env["registry"]
    champion = registry.load_champion_model()

    # Log drifted predictions with delayed labels into store
    drifted_df = _score_into_df(
        champion.model,
        generate_churn_batch(n_samples=200, seed=202, regime="drifted"),
        champion.version,
    )
    records = []
    for row in drifted_df.to_dict(orient="records"):
        row["request_id"] = str(uuid.uuid4())
        records.append(row)
    store.log_predictions(records)

    app = create_app(settings=settings, store=store, start_scheduler=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        eval_resp = client.post("/evaluate")
        assert eval_resp.status_code == 200
        body = eval_resp.json()
        assert body["status"] == "evaluated"
        assert body["summary"]["dataset_drift"] is True

        metrics_text = client.get("/metrics").text
        assert "ml_dataset_drift_detected 1.0" in metrics_text
        assert "ml_dataset_drift_share" in metrics_text
        assert "ml_feature_drift_score" in metrics_text
        assert "ml_missing_values_share" in metrics_text
        assert "ml_model_f1_score" in metrics_text

        reports_html = client.get("/reports").text
        assert "drift_report_v" in reports_html

        ref_resp = client.post("/reference/refresh")
        assert ref_resp.status_code == 200
        assert ref_resp.json()["status"] == "refreshed"
