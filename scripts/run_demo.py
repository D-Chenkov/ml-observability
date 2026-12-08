"""End-to-end showcase runner: Baseline -> Drift Spike -> Alert Webhook -> MLflow Retrain -> Recovery."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.simulate_traffic import send_traffic_phase  # noqa: E402


def _wait_for_service(url: str, label: str, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    with httpx.Client(timeout=5.0) as client:
        while time.time() < deadline:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    print(f"  [OK] {label} is healthy ({url})")
                    return
            except Exception:
                pass
            time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for {label} at {url}")


def _trigger_monitor_eval(monitor_url: str) -> dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        r = client.post(f"{monitor_url.rstrip('/')}/evaluate")
        r.raise_for_status()
        return r.json()


def _get_active_version(api_url: str) -> int:
    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"{api_url.rstrip('/')}/health")
        r.raise_for_status()
        return int(r.json()["model_version"])


def _get_retrainer_status(retrainer_url: str) -> dict[str, Any]:
    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"{retrainer_url.rstrip('/')}/status")
        r.raise_for_status()
        return r.json()


def run_end_to_end_demo(
    api_url: str = "http://localhost:8000",
    monitor_url: str = "http://localhost:8001",
    retrainer_url: str = "http://localhost:8002",
    grafana_url: str = "http://localhost:3000",
    baseline_wait_s: int = 20,
    alert_timeout_s: int = 90,
) -> int:
    print("=" * 76)
    print("ML OBSERVABILITY & DRIFT-TRIGGERED RETRAINING — END-TO-END LIVE DEMO")
    print("=" * 76)

    print("\n[0/4] Verifying live stack readiness...")
    _wait_for_service(f"{api_url}/ready", "FastAPI Model Service")
    _wait_for_service(f"{monitor_url}/health", "Evidently Monitor Service")
    _wait_for_service(f"{retrainer_url}/health", "Retrainer Webhook Service")
    _wait_for_service(f"{grafana_url}/api/health", "Grafana Dashboard & Alerting")

    initial_version = _get_active_version(api_url)
    print(f"  Active @champion at start: v{initial_version}")

    # STAGE 1: Healthy Baseline Traffic
    print("\n[1/4] Sending healthy BASELINE production traffic + delayed labels...")
    base_res = send_traffic_phase(
        api_url=api_url,
        phase="baseline",
        count=320,
        batch_size=32,
        interval=0.25,
        seed=101,
        send_feedback=True,
    )
    eval_base = _trigger_monitor_eval(monitor_url)
    s_base = eval_base.get("summary", {})
    print(
        f"  Baseline traffic sent: {base_res['sent']} rows (v{base_res['model_versions'][0]}) | "
        f"drift={s_base.get('dataset_drift')} | drift_share={s_base.get('drift_share'):.2%} | "
        f"missing={s_base.get('missing_values_share'):.2%} | F1={s_base.get('f1_score')}"
    )
    print(f"  Holding {baseline_wait_s}s so Prometheus/Grafana record a clear green baseline...")
    time.sleep(baseline_wait_s)

    # STAGE 2: Controlled Drift Injection (Covariate + Missingness + Concept Shift + 422 noise)
    print("\n[2/4] Injecting DRIFTED batch (price/contract shift + 12% ETL nulls + concept shift)...")
    drift_res = send_traffic_phase(
        api_url=api_url,
        phase="drifted",
        count=520,
        batch_size=40,
        interval=0.22,
        seed=202,
        send_feedback=True,
        inject_errors=6,
    )
    eval_drift = _trigger_monitor_eval(monitor_url)
    s_drift = eval_drift.get("summary", {})
    print(
        f"  Drifted traffic sent: {drift_res['sent']} rows (+{drift_res['validation_errors_422']} 422s) | "
        f"drift={s_drift.get('dataset_drift')} | drift_share={s_drift.get('drift_share'):.2%} | "
        f"pred_drift={s_drift.get('prediction_drift_score'):.3f} | "
        f"missing={s_drift.get('missing_values_share'):.2%} | F1={s_drift.get('f1_score')}"
    )

    # STAGE 3: Wait for Grafana Unified Alerting Webhook -> Retrainer -> MLflow Promotion -> Hot Reload
    print(
        f"\n[3/4] Waiting up to {alert_timeout_s}s for Grafana Unified Alerting to fire webhook "
        "-> MLflow Champion-vs-Challenger gate -> FastAPI hot-reload..."
    )
    deadline = time.time() + alert_timeout_s
    promoted_version = initial_version
    while time.time() < deadline:
        cur_version = _get_active_version(api_url)
        if cur_version > initial_version:
            promoted_version = cur_version
            break
        # Keep slight traffic trickle + monitor metrics fresh during alert evaluation window
        time.sleep(4.0)
        print(f"  ... polling active model version (currently v{cur_version})")

    if promoted_version <= initial_version:
        print("  [ERROR] Timed out waiting for automated Grafana webhook retraining promotion!")
        print("  Retrainer status:", _get_retrainer_status(retrainer_url))
        return 1

    ret_status = _get_retrainer_status(retrainer_url)
    last_res = ret_status.get("last_result") or {}
    print(
        f"  [PROMOTED] Zero-downtime hot-reload complete: v{initial_version} -> v{promoted_version}!"
    )
    print(
        f"  Gate verdict: {last_res.get('gate_reason')} "
        f"(MLflow run_id={last_res.get('mlflow_run_id')})"
    )

    # STAGE 4: Post-Retraining Recovery Traffic
    print("\n[4/4] Sending POST-RETRAIN traffic under the new regime to verify recovery...")
    time.sleep(10.0)  # Let Grafana plot the step-change and reset cleanly
    rec_res = send_traffic_phase(
        api_url=api_url,
        phase="post_retrain",
        count=320,
        batch_size=32,
        interval=0.25,
        seed=303,
        send_feedback=True,
    )
    eval_rec = _trigger_monitor_eval(monitor_url)
    s_rec = eval_rec.get("summary", {})
    print(
        f"  Recovery traffic sent: {rec_res['sent']} rows (v{rec_res['model_versions'][0]}) | "
        f"drift={s_rec.get('dataset_drift')} | drift_share={s_rec.get('drift_share'):.2%} | "
        f"pred_drift={s_rec.get('prediction_drift_score'):.3f} | F1={s_rec.get('f1_score')}"
    )

    print("\n" + "=" * 76)
    print("END-TO-END DEMO COMPLETE")
    print(f"  Grafana Dashboard : {grafana_url}")
    print("  MLflow Tracking   : http://localhost:5000")
    print(f"  Evidently Reports : {monitor_url}/reports")
    print("  Prometheus UI     : http://localhost:9090/targets")
    print("=" * 76)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full end-to-end observability & recovery demo.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--monitor-url", default="http://localhost:8001")
    parser.add_argument("--retrainer-url", default="http://localhost:8002")
    parser.add_argument("--grafana-url", default="http://localhost:3000")
    parser.add_argument("--baseline-wait", type=int, default=20)
    parser.add_argument("--alert-timeout", type=int, default=90)
    args = parser.parse_args()

    return run_end_to_end_demo(
        api_url=args.api_url,
        monitor_url=args.monitor_url,
        retrainer_url=args.retrainer_url,
        grafana_url=args.grafana_url,
        baseline_wait_s=args.baseline_wait,
        alert_timeout_s=args.alert_timeout,
    )


if __name__ == "__main__":
    sys.exit(main())
