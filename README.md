# Production ML Observability & Drift-Triggered Retraining Platform

> **End-to-End Closed-Loop MLOps System:** Online FastAPI Inference + PostgreSQL Telemetry + Evidently AI Drift & Performance Monitoring + Prometheus & Pre-Provisioned Grafana Unified Alerting + Automated MLflow Champion-vs-Challenger Retraining + Zero-Downtime Hot Reload + Kubernetes Blueprints & GitHub Actions CI/CD.

**STATUS:** Verified end-to-end across all 8 containerized services (`docker compose up --build -d`), automated test suite (`13/13` passing), and GitHub Actions CI/CD parity.

---

## System Architecture

```mermaid
flowchart LR
    Sim["Traffic & Drift Simulator\n(scripts/simulate_traffic.py)"]
    API["FastAPI Model Service\n:8000 (/predict, /feedback,\n/reload-model, /metrics)"]
    PG[("PostgreSQL 16\n(telemetry + mlflow DBs)")]
    MLF["MLflow Tracking &\nModel Registry\n:5000 (--serve-artifacts)"]
    Mon["Evidently AI Monitor\n:8001 (/evaluate, /reports,\n/reference/refresh, /metrics)"]
    Prom["Prometheus TSDB\n:9090 (5s scrape)"]
    Graf["Grafana 11 + Unified Alerting\n:3000 (Pre-Provisioned UI\n& Webhook Alert Rules)"]
    Ret["Retrainer Orchestrator\n:8002 (/webhook/drift-alert,\n4-Check Promotion Gate)"]

    Sim -- "POST /predict & /feedback" --> API
    API -- "Log predictions & delayed labels" --> PG
    API <-- "Load @champion model" --> MLF

    PG -- "Version-isolated sliding window" --> Mon
    Mon -- "Save drift_runs + HTML/JSON" --> PG

    API -- "/metrics (latency p95, RPS, 422s)" --> Prom
    Mon -- "/metrics (drift share, Wasserstein/JS, F1, nulls)" --> Prom
    Ret -- "/metrics (promotions, gate F1)" --> Prom

    Prom -- "PromQL queries & alert eval" --> Graf
    Graf -- "Webhook POST (status=firing)" --> Ret

    Ret -- "Adaptive post-shift window" --> PG
    Ret -- "Log runs & promote @champion" --> MLF
    Ret -- "POST /reload-model (RLock swap)" --> API
    Ret -- "POST /reference/refresh (new baseline)" --> Mon
```

---

## Live End-to-End Verification Results

Running `uv run python scripts/run_demo.py` executes a full four-stage production incident and automated recovery on live traffic:

| Lifecycle Stage | Model Version | Feature Drift Share | Prediction Drift (Wasserstein) | Missing Values (`TotalCharges`) | Live Window F1 | PR-AUC | Grafana Alert State |
|---|---|---|---|---|---|---|---|
| **1. Baseline (Healthy)** | `v2` (`@champion`) | `12.5%` (`False`) | `0.13` | `0.0%` | **`0.854`** | `0.922` | `Normal` |
| **2. Drift + Concept Shift Injection** | `v2` (stale) | **`87.5%`** (`7/8` cols) | **`1.48`** | **`12.3%`** | **`0.347`** | `0.208` | **`FIRING`** -> Webhook Sent |
| **3. MLflow Champion-vs-Challenger Gate** | `v2 -> v3` | Gate Holdout (`n=120`) | — | Learned via `FixedMissingIndicator` | **`0.326 -> 0.769`** (`+0.444`) | **`0.208 -> 0.868`** | **PROMOTED** (`5.56ms` p95) |
| **4. Post-Retraining Recovery** | `v3` (`@champion`) | **`0.0%`** (`False`) | **`0.133`** | `11.3%` (tracked) | **`0.771`** | **`0.860`** (`0.947` ROC-AUC) | **`RESOLVED`** |

### 1. Live Grafana Dashboard — Baseline, Drift Spike, Alert Firing & Automated Recovery
Full pre-provisioned 4-row dashboard showing the `0% -> 87.5%` drift spike, vertical Grafana Unified Alerting `Pending -> Firing -> Resolved` annotations, `TotalCharges` missing-value spike (`12.3%`), F1 drop (`0.854 -> 0.347`) and rebound (`0.771`), zero-downtime `v2 -> v3` version rollout, sub-millisecond FastAPI serving latency (`p50 250µs / p95 475µs / p99 495µs`), and injected `HTTP 422` validation errors:

![Grafana Live ML Observability Dashboard](docs/images/grafana_dashboard.png)

### 2. Evidently AI Interactive Data Drift Report (`7/8` Features Drifted)
Served live from `http://localhost:8001/reports`, showing normed Wasserstein distances on numerical features (`SupportTickets = 1.844`, `MonthlyCharges = 1.275`, `tenure = 0.606`) and Jensen-Shannon distances on categorical features (`PaymentMethod`, `Contract`, `PaperlessBilling`, `InternetService`):

![Evidently AI Data Drift Report](docs/images/evidently_drift_report.png)

### 3. MLflow Model Registry (`@champion` Alias Promotion & Rollback Traceability)
Automated promotion of `Version 3` to `@champion` with `previous_champion_version: 2` and `promotion_reason` tags persisted for 1-step rollback, alongside the latest evaluated `@challenger` candidate:

![MLflow Model Registry](docs/images/mlflow_registry.png)

### 4. Provisioned Grafana Unified Alerting Rules
All three alert rules (`MLDataDriftDetected`, `MLModelPerformanceDegraded`, `MLServingHighLatencyP95`) provisioned as code via YAML and cleanly returning to `Normal` after recovery:

![Grafana Unified Alerting Rules](docs/images/grafana_alerts.png)

---

## One-Command Quickstart

### Prerequisites
- Docker Desktop (Engine + Compose v2)
- Python 3.12 + [`uv`](https://docs.astral.sh/uv/) (for running the host demo script & tests)

### 1. Spin Up the Entire 8-Service Stack
```bash
docker compose up --build -d
```
This automatically starts PostgreSQL 16 (initializing isolated `telemetry` and `mlflow` databases), MLflow Tracking Server (`--serve-artifacts`), a one-shot `bootstrap` container (trains & compares `LogisticRegression` vs `HistGradientBoostingClassifier`, registers `@champion`, seeds the reference baseline), FastAPI (`:8000`), Evidently Monitor (`:8001`), Retrainer (`:8002`), Prometheus (`:9090`), and Grafana (`:3000`).

### 2. Trigger the Live Drift Injection & Automated Retraining Demo
```bash
uv sync --python 3.12
uv run python scripts/run_demo.py
```

### 3. Explore Live Services

| Service | Local URL | Purpose |
|---|---|---|
| **Grafana Dashboard** | `http://localhost:3000` | Pre-provisioned home dashboard (`admin`/`admin`, anonymous access enabled) |
| **MLflow Tracking & Registry** | `http://localhost:5000` | Experiment runs, Champion-vs-Challenger metrics, `@champion` / `@challenger` aliases |
| **Evidently HTML Reports** | `http://localhost:8001/reports` | Interactive per-window Data Drift & Missingness HTML drill-downs |
| **FastAPI Serving Docs** | `http://localhost:8000/docs` | `/predict`, `/predict/batch`, `/feedback`, `/reload-model`, `/metrics`, `/ready` |
| **Retrainer Status & Audit** | `http://localhost:8002/status` | Live cooldown state, gate verdict history, `/retrain/manual`, `/metrics` |
| **Prometheus Targets** | `http://localhost:9090/targets` | 5s scrape health across `ml-api`, `ml-monitor`, and `ml-retrainer` |

### Tear Down
```bash
docker compose down -v
```

---

## Key Engineering Decisions & Production Tradeoffs

1. **Decoupled Monitoring & Dual-DB PostgreSQL (No Cross-Container SQLite WAL)**
   - Statistical drift computation (`monitor:8001`) and retraining (`retrainer:8002`) run completely off the FastAPI inference hot path (`api:8000`), keeping online `p95` scoring latency under `1ms`.
   - Using a single `postgres:16-alpine` container hosting separate `telemetry` and `mlflow` databases prevents cross-container SQLite WAL `-shm` lock corruption under concurrent writers.
2. **Version-Isolated Sliding Windows**
   - `monitor` queries trailing predictions filtered to `model_version == active_reference_version`. Without version isolation, stale pre-retraining `v2` predictions still inside the trailing 300-row window would continue triggering false drift alerts right after `v3` deploys.
3. **Resilient Missingness Handling (`FixedMissingIndicator`)**
   - Rather than scikit-learn's dynamic `MissingIndicator` (which emits 0 columns when clean baseline training data has zero nulls), a custom `FixedMissingIndicator` transformer *always* emits binary missingness flags before median imputation. When an upstream billing ETL outage injects `12–14%` nulls into `TotalCharges`, online serving remains `200 OK` without crashing, and the retrained model learns billing-outage missingness as a predictive churn signal.
4. **Concept-Drift-Aware Adaptive Windowing & Replay**
   - Retraining evaluates the live `@champion` on the strict chronological trailing holdout slice *first*. When Champion F1 degrades below the `0.72` SLA floor (confirming $P(Y \mid X)$ concept shift), Challenger training scopes to the active post-shift window with exponential recency weighting rather than mixing contradictory pre-shift baseline rows or stale reference replay. Under pure covariate shift, it blends a recency-weighted replay buffer to prevent catastrophic forgetting.
5. **4-Check Champion-vs-Challenger Promotion Gate & Anti-Storm Cooldown Lock**
   - A candidate Challenger is promoted to MLflow `@champion` **only** if it passes: (a) F1 lift `>= +0.02` over Champion and F1 `>= 0.72` floor, (b) non-regressing `PR-AUC`, (c) non-degenerate class prediction balance (`2%–98%`), and (d) single-row `p95` latency `< 50ms`.
   - The webhook receiver enforces an atomic in-flight lock + cooldown window (`ML_OBS_RETRAIN_COOLDOWN_SECONDS`) to stop alert storms from triggering duplicate parallel runs, and ignores `status="resolved"` webhook notifications.
6. **Zero-Downtime Model Hot-Reload & MLflow `--serve-artifacts`**
   - FastAPI swaps the in-memory model behind a `threading.RLock()` on `POST /reload-model`, while MLflow runs with `--serve-artifacts` over HTTP using `psycopg2-binary`—eliminating shared filesystem mounts and MinIO/S3 overhead.

---

## GCP Professional ML Engineer (PMLE) Architecture Mapping

| Local Open-Source Component | GCP Production Equivalent |
|---|---|
| FastAPI `/predict` + `/reload-model` (`@champion`) | **Vertex AI Online Prediction Endpoint** + Traffic Split |
| PostgreSQL `predictions` + `reference_rows` | **BigQuery Prediction Logging** + Vertex AI Feature Store / Training Baseline |
| Evidently AI Monitor (Wasserstein / JS vs reference) | **Vertex AI Model Monitoring** (**Training-Serving Skew** vs **Prediction Drift**) |
| Prometheus + Pre-Provisioned Grafana Dashboards | **Cloud Monitoring** Metrics + Dashboards |
| Grafana Unified Alerting Webhook -> `retrainer` | **Cloud Monitoring Alerting -> Pub/Sub / Eventarc -> Vertex AI Pipelines (KFP v2)** |
| MLflow Tracking + `@champion` / `@challenger` Aliases | **Vertex AI Experiments** + **Vertex AI Model Registry** + **Vertex ML Metadata** |
| GitHub Actions CI/CD + `k8s/` Manifests | **Cloud Build** + **Artifact Registry** + **GKE** |

---

## Repository Structure

```text
observability-ml/
├── .github/workflows/
│   ├── ci.yml                      # Ruff lint + 13 hermetic pytest unit/integration/config checks
│   └── drift_retrain.yml           # Scheduled / workflow_dispatch / repository_dispatch CI drift gate
├── config/
│   ├── postgres/init.sql           # Creates isolated `mlflow` DB alongside `telemetry` DB
│   ├── prometheus/prometheus.yml   # 5s scrape config for api, monitor, and retrainer
│   └── grafana/
│       ├── dashboards/ml_observability.json
│       └── provisioning/           # Datasource, dashboard provider, webhook contact point & 3 alert rules
├── docker/Dockerfile               # Non-root Python 3.12-slim + uv multi-service image
├── k8s/                            # Production K8s manifests (Namespace, ConfigMap, Deployments, Probes, CronJob)
├── docs/
│   ├── images/                     # Live captured Grafana, Evidently, and MLflow screenshots
│   └── runbook.md                  # Incident triage matrix, cooldown overrides, and instant alias rollback
├── scripts/
│   ├── bootstrap.py                # One-shot DB init + baseline model selection & reference seeding
│   ├── simulate_traffic.py         # Reproducible CLI for baseline, drifted, and post-retrain cohorts
│   ├── run_demo.py                 # 4-stage orchestrated live demo runner
│   └── ci_drift_retrain.py         # Self-contained CI/CD drift evaluation & gated retraining runner
├── src/ml_obs/
│   ├── config.py                   # Pydantic Settings (env-driven)
│   ├── data/generator.py           # Deterministic 8-feature Telco Churn + covariate/null/concept shift engine
│   ├── db/store.py                 # SQLAlchemy 2.0 telemetry & audit repository
│   ├── ml/                         # pipeline.py (FixedMissingIndicator), registry.py (MLflow), trainer.py (gate)
│   ├── api/                        # FastAPI serving service + Prometheus metrics
│   ├── monitor/                    # Evidently AI evaluator + version-isolated background loop
│   └── retrainer/                  # Grafana webhook handler + cooldown lock + downstream reloader
├── tests/                          # 13 hermetic unit, API, monitor, retrainer, and config validation tests
└── docker-compose.yml              # One-command 8-service local stack
```

---

## Local Testing & CI Validation

All tests run hermetically (in-memory/temp SQLite + temporary local MLflow store — no Docker required):

```bash
uv run ruff check src tests scripts
uv run pytest -v
uv run python scripts/ci_drift_retrain.py
```

For production triage procedures, cooldown inspection, and 1-step MLflow alias rollback, see [docs/runbook.md](docs/runbook.md).
