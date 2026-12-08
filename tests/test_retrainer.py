"""Tests for Grafana webhook handling, cooldown idempotency, and gated MLflow promotion."""

from __future__ import annotations

import uuid
from typing import Any

import httpx
from fastapi.testclient import TestClient

from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch
from ml_obs.retrainer.main import create_app


def test_webhook_firing_promotes_challenger_and_enforces_cooldown(
    bootstrapped_env: dict[str, Any],
) -> None:
    settings = bootstrapped_env["settings"]
    store = bootstrapped_env["store"]
    registry = bootstrapped_env["registry"]
    champion = registry.load_champion_model()

    # Seed BOTH pre-drift baseline AND post-drift labeled telemetry (mirrors real production DB)
    baseline_df = generate_churn_batch(n_samples=320, seed=101, regime="baseline")
    drifted_df = generate_churn_batch(n_samples=500, seed=202, regime="drifted")

    records = []
    for tag, frame in (("baseline", baseline_df), ("drifted", drifted_df)):
        probs = champion.model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
        preds = (probs >= 0.5).astype(int)
        for idx, row in enumerate(frame.to_dict(orient="records")):
            rec = {col: row[col] for col in FEATURE_COLUMNS}
            rec.update(
                {
                    "request_id": str(uuid.uuid4()),
                    "prediction": int(preds[idx]),
                    "churn_probability": float(probs[idx]),
                    "model_version": champion.version,
                    "actual_label": int(row[TARGET_COLUMN]),
                    "batch_tag": tag,
                }
            )
            records.append(rec)
    store.log_predictions(records)

    # Capture downstream /reload-model and /reference/refresh webhook calls via MockTransport
    downstream_calls: list[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        downstream_calls.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json={"status": "ok"})

    def client_factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(mock_handler))

    app = create_app(
        settings=settings,
        store=store,
        registry_client=registry,
        http_client_factory=client_factory,
    )

    with TestClient(app) as client:
        # 1. Resolved Grafana notification must be ignored cleanly
        res_ignored = client.post(
            "/webhook/drift-alert?sync=true",
            json={"status": "resolved", "title": "MLDataDriftDetected"},
        )
        assert res_ignored.status_code == 202
        assert res_ignored.json()["status"] == "ignored"

        # 2. Firing Grafana webhook retrains, promotes Challenger, and notifies downstream services
        res_fire = client.post(
            "/webhook/drift-alert?sync=true",
            json={
                "status": "firing",
                "title": "MLDataDriftDetected",
                "commonLabels": {"alertname": "MLDataDriftDetected", "severity": "critical"},
                "message": "Dataset drift share breached 50%",
            },
        )
        assert res_fire.status_code == 202
        body = res_fire.json()
        assert body["status"] == "completed"
        result = body["result"]
        assert result["promoted"] is True, result
        assert result["challenger_version"] > champion.version
        assert registry.get_champion_version() == result["challenger_version"]
        assert "POST /reload-model" in downstream_calls
        assert "POST /reference/refresh" in downstream_calls

        # 3. Immediate duplicate webhook must be blocked by cooldown lock
        res_dup = client.post(
            "/webhook/drift-alert?sync=true",
            json={"status": "firing", "title": "MLDataDriftDetected"},
        )
        assert res_dup.status_code == 202
        assert res_dup.json()["status"] == "skipped"
        assert "cooldown" in res_dup.json()["reason"]

        # 4. Status & Prometheus metrics verification
        status_body = client.get("/status").json()
        assert status_body["active_champion_version"] == result["challenger_version"]
        assert len(status_body["recent_runs"]) == 1
        assert status_body["recent_runs"][0]["promoted"] is True

        metrics_text = client.get("/metrics").text
        assert 'ml_retrain_runs_total{outcome="promoted"} 1.0' in metrics_text
        assert 'ml_retrain_runs_total{outcome="skipped_cooldown"} 1.0' in metrics_text
