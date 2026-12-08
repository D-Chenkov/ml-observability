"""Tests for the FastAPI inference service, Prometheus metrics, and zero-downtime reload."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from ml_obs.api.main import create_app


def _sample_payload(**overrides: Any) -> dict[str, Any]:
    base = {
        "tenure": 12.0,
        "MonthlyCharges": 89.5,
        "TotalCharges": 1074.0,
        "SupportTickets": 3.0,
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
        "PaperlessBilling": "Yes",
        "batch_tag": "test",
    }
    base.update(overrides)
    return base


def test_predict_batch_feedback_validation_and_reload(bootstrapped_env: dict[str, Any]) -> None:
    settings = bootstrapped_env["settings"]
    store = bootstrapped_env["store"]
    registry = bootstrapped_env["registry"]
    champion = registry.load_champion_model()

    app = create_app(
        settings=settings,
        store=store,
        registry_client=registry,
        initial_champion=champion,
    )

    with TestClient(app) as client:
        assert client.get("/health").json()["model_version"] == champion.version
        assert client.get("/ready").status_code == 200

        # 1. Single prediction (including missing TotalCharges = None -> HTTP 200!)
        resp = client.post("/predict", json=_sample_payload(TotalCharges=None))
        assert resp.status_code == 200
        pred_body = resp.json()
        assert pred_body["prediction"] in (0, 1)
        assert 0.0 <= pred_body["churn_probability"] <= 1.0
        assert pred_body["model_version"] == champion.version

        # 2. Delayed ground-truth feedback ingestion
        fb = client.post(
            "/feedback",
            json={"items": [{"request_id": pred_body["request_id"], "actual_label": 1}]},
        )
        assert fb.status_code == 200
        assert fb.json()["updated"] == 1

        # 3. Batch prediction
        batch_resp = client.post(
            "/predict/batch",
            json={"items": [_sample_payload(), _sample_payload(Contract="Two year", tenure=60)]},
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 2
        assert store.count_predictions() == 3

        # 4. Malformed payload triggers HTTP 422 + error counter
        bad_resp = client.post("/predict", json=_sample_payload(tenure=-5, Contract="Invalid"))
        assert bad_resp.status_code == 422

        # 5. Zero-downtime model hot-reload
        reload_resp = client.post("/reload-model")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["active_version"] == champion.version

        # 6. Prometheus metrics exposition check
        metrics_text = client.get("/metrics").text
        assert "ml_active_model_version" in metrics_text
        assert "ml_prediction_latency_seconds_bucket" in metrics_text
        assert 'ml_api_prediction_errors_total{error_type="validation_error"} 1.0' in metrics_text
        assert "ml_api_model_reloads_total 1.0" in metrics_text
        assert "ml_feedback_labels_total 1.0" in metrics_text
