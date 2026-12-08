"""Configuration & infrastructure manifest validation tests (Docker, Prometheus, Grafana, K8s, CI)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_docker_compose_and_prometheus_configs_valid() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    expected_services = {
        "postgres",
        "mlflow",
        "bootstrap",
        "api",
        "monitor",
        "retrainer",
        "prometheus",
        "grafana",
    }
    assert expected_services.issubset(set(compose["services"].keys()))

    prom = yaml.safe_load(
        (REPO_ROOT / "config/prometheus/prometheus.yml").read_text(encoding="utf-8")
    )
    job_names = {job["job_name"] for job in prom["scrape_configs"]}
    assert {"ml-api", "ml-monitor", "ml-retrainer"}.issubset(job_names)


def test_grafana_provisioning_and_dashboard_alignment() -> None:
    ds = yaml.safe_load(
        (REPO_ROOT / "config/grafana/provisioning/datasources/prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    ds_uid = ds["datasources"][0]["uid"]
    assert ds_uid == "prometheus"

    dash = json.loads(
        (REPO_ROOT / "config/grafana/dashboards/ml_observability.json").read_text(
            encoding="utf-8"
        )
    )
    assert dash["uid"] == "ml-observability-main"
    panel_ids = {p["id"] for p in dash["panels"]}
    assert {10, 20, 30}.issubset(panel_ids)

    alerts = yaml.safe_load(
        (REPO_ROOT / "config/grafana/provisioning/alerting/alert_rules.yml").read_text(
            encoding="utf-8"
        )
    )
    rules = alerts["groups"][0]["rules"]
    assert len(rules) >= 2
    for rule in rules:
        assert rule["annotations"]["__dashboardUid__"] == dash["uid"]
        assert int(rule["annotations"]["__panelId__"]) in panel_ids

    cp = yaml.safe_load(
        (REPO_ROOT / "config/grafana/provisioning/alerting/contact_points.yml").read_text(
            encoding="utf-8"
        )
    )
    webhook_url = cp["contactPoints"][0]["receivers"][0]["settings"]["url"]
    assert "/webhook/drift-alert" in webhook_url


def test_k8s_and_github_workflows_parse_cleanly() -> None:
    k8s_files = list((REPO_ROOT / "k8s").glob("*.yaml"))
    assert len(k8s_files) >= 4
    for path in k8s_files:
        docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        assert all(isinstance(d, dict) and "kind" in d for d in docs)

    for wf in (REPO_ROOT / ".github/workflows").glob("*.yml"):
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert "jobs" in parsed
