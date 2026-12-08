"""Reproducible production traffic & controlled drift injection CLI."""

from __future__ import annotations

import argparse
import math
import sys
import time
import uuid
from typing import Any

import httpx

from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch


def _serialize_row(row: dict[str, Any], batch_tag: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "request_id": str(uuid.uuid4()),
        "batch_tag": batch_tag,
    }
    for col in FEATURE_COLUMNS:
        val = row[col]
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            payload[col] = None
        else:
            payload[col] = val
    return payload


def send_traffic_phase(
    api_url: str,
    phase: str,
    count: int = 300,
    batch_size: int = 25,
    interval: float = 0.2,
    seed: int = 101,
    send_feedback: bool = True,
    inject_errors: int = 0,
    drift_factor: float | None = None,
    missing_rate: float | None = None,
    concept_shift: float | None = None,
) -> dict[str, Any]:
    """Send a reproducible batch of baseline, drifted, or post-retrain traffic to FastAPI."""
    regime = "baseline" if phase == "baseline" else "drifted"
    df = generate_churn_batch(
        n_samples=count,
        seed=seed,
        regime=regime,
        drift_factor=drift_factor,
        missing_rate=missing_rate,
        concept_shift=concept_shift,
        include_target=True,
    )

    base = api_url.rstrip("/")
    sent = 0
    feedback_sent = 0
    errors_sent = 0
    versions_seen: set[int] = set()
    pred_positive = 0

    with httpx.Client(timeout=30.0) as client:
        for start in range(0, len(df), batch_size):
            chunk = df.iloc[start : start + batch_size]
            records = chunk.to_dict(orient="records")
            items = [_serialize_row(rec, batch_tag=phase) for rec in records]

            resp = client.post(f"{base}/predict/batch", json={"items": items})
            resp.raise_for_status()
            body = resp.json()
            versions_seen.add(int(body["model_version"]))
            sent += int(body["count"])
            pred_positive += sum(int(p["prediction"]) for p in body["predictions"])

            if send_feedback:
                fb_items = [
                    {
                        "request_id": item["request_id"],
                        "actual_label": int(rec[TARGET_COLUMN]),
                    }
                    for item, rec in zip(items, records, strict=True)
                ]
                fb_resp = client.post(f"{base}/feedback", json={"items": fb_items})
                fb_resp.raise_for_status()
                feedback_sent += int(fb_resp.json()["updated"])

            if interval > 0:
                time.sleep(interval)

        # Optional malformed requests to surface HTTP 422 schema validation errors in Prometheus
        for _ in range(inject_errors):
            bad_payload = {
                "tenure": -10,
                "MonthlyCharges": 75.0,
                "TotalCharges": 500.0,
                "SupportTickets": 1,
                "Contract": "Invalid-Contract-Enum",
                "PaymentMethod": "Electronic check",
                "InternetService": "Fiber optic",
                "PaperlessBilling": "Yes",
            }
            err_resp = client.post(f"{base}/predict", json=bad_payload)
            if err_resp.status_code == 422:
                errors_sent += 1

    return {
        "phase": phase,
        "sent": sent,
        "feedback_sent": feedback_sent,
        "validation_errors_422": errors_sent,
        "model_versions": sorted(versions_seen),
        "predicted_churn_rate": round(pred_positive / max(1, sent), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Send baseline or controlled drifted traffic to the FastAPI inference service."
    )
    parser.add_argument(
        "--phase",
        choices=["baseline", "drifted", "post_retrain"],
        default="baseline",
    )
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--inject-errors", type=int, default=0)
    args = parser.parse_args()

    summary = send_traffic_phase(
        api_url=args.api_url,
        phase=args.phase,
        count=args.count,
        batch_size=args.batch_size,
        interval=args.interval,
        seed=args.seed,
        send_feedback=not args.no_feedback,
        inject_errors=args.inject_errors,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
