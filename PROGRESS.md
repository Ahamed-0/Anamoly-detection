# Project Progress: Time-Series Anomaly Platform with Explainable Alerts

## Environment & Tooling Notes
- Local host OS: Windows (Python 3.14.3, `uv 0.13.13`, `.venv` created and all runtime + dev dependencies installed).
- Docker Desktop / Docker CLI: Not installed on host (`docker` command unavailable), so live container startup (`cp .env.example .env && docker compose up --build`) could not be executed locally and is marked **BLOCKED (Docker not installed on host)** until run on a Docker-enabled machine or CI. All YAML/JSON/SQL definitions, FastAPI endpoints, SQLAlchemy 2.0 repositories, pure detection modules, explanation layers, Holt-Winters forecast, feedback tuner, scheduler, HTMX UI, Prometheus instrumentation, Telegram notifier, evaluation scripts, and demo script are implemented and verified locally.

---

## Task List & Phase Gates

### Phase 0 — Foundations
- [x] Initialize repository configuration (`pyproject.toml`, `.gitignore`, `.env.example`, `.pre-commit-config.yaml`)
- [x] Write `Dockerfile` and `docker-compose.yml` (db with TimescaleDB healthcheck, api, grafana)
- [x] Implement `app/config.py`, `app/logging_conf.py`, `app/main.py`, `app/api/health.py` (`/healthz`), CORS & request size limit middleware
- [x] Configure `.github/workflows/ci.yml` (Ruff, mypy, pytest with coverage)
- [x] Add Phase 0 tests (`tests/test_health.py`) and run acceptance checks (`ruff`, `mypy`, `pytest`)

### Phase 1 — Schema + Simulator + Ingest Endpoints
- [x] Create `sql/init.sql` with TimescaleDB extension, hypertable, all 9 tables, constraints, and indexes
- [x] Create `app/db.py` (SQLAlchemy 2.0 engine/session) and ORM models / `app/schemas.py`
- [x] Implement repositories (`app/repositories/readings.py`, `anomalies.py`, `thresholds.py`, `baselines.py`)
- [x] Implement `app/simulator/generator.py` (90 days hourly, daily/weekly seasonality, slow trend, noise, seeded, 15-20 labelled anomalies, 3 profiles, CSV export)
- [x] Implement API endpoints (`POST /metrics`, `GET /metrics`, `POST /ingest/{id}` JSON/CSV, `POST /simulate`)
- [x] Add Phase 1 tests (`tests/test_api_phase1.py`) and run acceptance checks

### Phase 2 — Baseline, Z-Score, Incidents, Evaluation v1, First Grafana Panel
- [x] Implement pure `app/detection/baseline.py` (weekday-hour median/MAD, MAD floor, >=4 sample fallback, >=14d cold-start check)
- [x] Implement pure `app/detection/zscore.py` and `app/detection/incidents.py`
- [x] Implement v1 `app/detection/pipeline.py` and `POST /detect/{id}`
- [x] Implement `evaluation/matching.py` (1-point tolerance, 1-to-1 matching) and `evaluation/run_benchmark.py` (v1)
- [x] Provision first Grafana datasource (`grafana/provisioning/datasources/datasources.yml`) & initial dashboard panel (`grafana/provisioning/dashboards/overview.json`)
- [x] Add Phase 2 tests (`tests/test_detection_v1.py`, `tests/test_evaluation_v1.py`) and run acceptance checks
- [x] **GATE 1**: Reviewed and approved to build Phases 3–6 end-to-end

### Phase 3 — Full Ensemble Detectors & Benchmark
- [x] Implement `stl_residual.py`, `isolation.py`, `levelshift.py`, `missing.py`, `ensemble.py`
- [x] Upgrade `pipeline.py` (rolling baseline refits + full ensemble + backward-compatible `run_detection_v1`) and idempotent `POST /detect/{id}`
- [x] Run full 3-seed benchmark (fixed-threshold baseline, individual detectors, ensemble) + `evaluation/ablation.py`

### Phase 4 — Explanations, Forecast, Full Grafana Dashboards
- [x] Implement `app/explain/templates.py`, `narrative.py`, `guard.py`
- [x] Implement `app/forecast/holtwinters.py`
- [x] Implement endpoints (`GET /anomalies`, `GET /anomalies/{id}`, `GET /metrics/{id}/baseline`, `GET /metrics/{id}/health`, `GET /metrics/{id}/forecast`)
- [x] Complete Grafana dashboards (`overview.json`, `platform_health.json`)

### Phase 5 — Feedback Loop, HTMX UI, Scheduler, Notifier, Prometheus
- [x] Implement `POST /anomalies/{id}/feedback` and `app/feedback/tuner.py`
- [x] Implement HTMX UI (`GET /ui/alerts`, `POST /ui/alerts/{id}/feedback`, `base.html`, `alerts.html`, `_alert_row.html`)
- [x] Implement `app/scheduler.py` (`max_instances=1`, `coalesce=True`)
- [x] Implement `app/notify/telegram.py` and `/metrics-prom` (`app/metrics_prom.py`)
- [x] Run `evaluation/feedback_experiment.py`

### Phase 6 — Real-Data Validation, Hardening, Final Benchmark & Docs
- [x] Implement `evaluation/real_data.py` (NAB `nyc_taxi.csv`) and write 3-seed final benchmark -> `evaluation/results.md`
- [x] Exceed >=80% coverage requirement across `app/detection/`, `app/explain/`, `app/feedback/` (93% achieved)
- [x] Write `README.md` and runnable `scripts/demo.py`
- [ ] Fresh-clone Docker Compose build (`cp .env.example .env && docker compose up --build`): **BLOCKED locally** (Docker CLI not installed on host)
- [x] **FINAL GATE**: Report prepared with observed evidence

---

## Acceptance Evidence Log

### Final Verification (Phases 0–6) — 2026-12-10
- `.venv\Scripts\ruff.exe check .`: **PASS** (`All checks passed!`)
- `.venv\Scripts\ruff.exe format --check .`: **PASS** (`61 files already formatted`)
- `.venv\Scripts\mypy.exe app evaluation`: **PASS** (`Success: no issues found in 50 source files`)
- `.venv\Scripts\pytest.exe --cov=app/detection --cov=app/explain --cov=app/feedback --cov-report=term-missing -v`: **PASS** (`31 passed`, total coverage **93%**: `detection/` 85–100%, `explain/` 93–97%, `feedback/tuner.py` 97%)
- `.venv\Scripts\python.exe -m evaluation.run_benchmark`: **PASS** (3 seeds: Ensemble F1 = `0.856 ± 0.057`, Fixed Baseline F1 = `0.187 ± 0.049`)
- `.venv\Scripts\python.exe -m evaluation.ablation`: **PASS** (Leave-one-out deltas recorded in `evaluation/results.md`)
- `.venv\Scripts\python.exe -m evaluation.feedback_experiment`: **PASS** (FP rate `0.377 -> 0.265`, F1 `0.755 -> 0.830`)
- `.venv\Scripts\python.exe -m evaluation.real_data`: **PASS** (NAB `nyc_taxi.csv`: `Recall = 1.000`, `Precision = 0.086`, `F1 = 0.159`)
- `.venv\Scripts\python.exe scripts\demo.py`: **PASS** (End-to-end simulate -> detect -> explain -> feedback -> forecast -> health)
- `docker compose up --build`: **BLOCKED / FAIL locally** (`docker` CLI not installed on this Windows host).
