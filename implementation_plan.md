# Implementation Plan: Time-Series Anomaly Platform with Explainable Alerts

## 1. Objective & Design Principles
Build an end-to-end, production-quality time-series anomaly detection platform with explainable alerts, interactive user feedback, adaptive sensitivity tuning, forecasting, and reproducible empirical evaluation.

Key architectural principles (defensible for viva):
1. **Pure Detection Core (`app/detection/`)**: Zero database calls, zero global mutable state, deterministic given fixed seeds. Functions accept `pandas.DataFrame` and explicit parameters, returning `pandas.DataFrame` or typed dataclasses. This makes unit testing fast, isolated, and reproducible.
2. **Separation of Concerns**:
   - **SQL / Repositories (`app/repositories/`)**: Persistence, aggregation, time-window lookups, idempotent upserts (`ON CONFLICT`), and parameterised SQLAlchemy 2.0 queries via `psycopg` 3.
   - **API (`app/api/`)**: Pydantic v2 validation, HTTP error mapping, pagination, HTMX partial rendering, Prometheus metrics.
   - **Service / Orchestration**: Connects repository reads -> pure detection/forecast/explanation -> repository writes -> notifications.
3. **Configuration & Security**: `pydantic-settings` from `.env` (commit only `.env.example`), explicit CORS origins, request body size limits, parameterised SQL only, no secrets in code.
4. **Honest Evaluation**: Event-level matching with 1-point tolerance, 3-seed synthetic benchmarks, ablation study, feedback tuner experiment, and real public dataset validation. No fabricated metrics.

---

## 2. Tech Stack
- **Runtime & Language**: Python >= 3.11 (containerized on Python 3.11-slim), `uv` for dependency management.
- **Data & ML**: `pandas`, `numpy`, `scikit-learn` (IsolationForest), `statsmodels` (STL, Holt-Winters `ExponentialSmoothing`).
- **Backend**: `FastAPI`, `Pydantic v2`, `pydantic-settings`, `SQLAlchemy 2.0`, `psycopg[binary]`, `APScheduler`, `Jinja2` + `HTMX`, `httpx` (Telegram & LLM HTTP calls), `prometheus-client`.
- **Storage & Visualization**: PostgreSQL 16 + TimescaleDB (`timescale/timescaledb:latest-pg16`), Grafana OSS (`grafana/grafana-oss`, provisioned via files).
- **Quality & CI**: `ruff`, `mypy`, `pre-commit`, `pytest`, `pytest-cov` (>=80% coverage on `app/detection/`, `app/explain/`, `app/feedback/`), GitHub Actions.

---

## 3. Repository Structure
```text
anomaly-platform/
  docker-compose.yml
  Dockerfile
  pyproject.toml
  .env.example
  .gitignore
  .pre-commit-config.yaml
  README.md
  implementation_plan.md
  PROGRESS.md
  .github/workflows/ci.yml
  sql/init.sql
  grafana/provisioning/
    datasources/datasources.yml
    dashboards/dashboards.yml
    dashboards/overview.json
    dashboards/platform_health.json
  app/
    __init__.py
    main.py
    config.py
    db.py
    schemas.py
    scheduler.py
    logging_conf.py
    api/
      __init__.py
      metrics.py
      ingest.py
      detect.py
      anomalies.py
      feedback.py
      simulate.py
      ui.py
      health.py
    detection/
      __init__.py
      baseline.py
      zscore.py
      stl_residual.py
      isolation.py
      levelshift.py
      missing.py
      ensemble.py
      incidents.py
      pipeline.py
    explain/
      __init__.py
      templates.py
      narrative.py
      guard.py
    feedback/
      __init__.py
      tuner.py
    forecast/
      __init__.py
      holtwinters.py
    notify/
      __init__.py
      telegram.py
    simulator/
      __init__.py
      generator.py
    repositories/
      __init__.py
      readings.py
      anomalies.py
      thresholds.py
      baselines.py
    templates/
      base.html
      alerts.html
      _alert_row.html
  evaluation/
    __init__.py
    run_benchmark.py
    matching.py
    feedback_experiment.py
    ablation.py
    real_data.py
    results.md
  tests/
```

---

## 4. Database Schema (`sql/init.sql`)
- `CREATE EXTENSION IF NOT EXISTS timescaledb;`
- `metrics(metric_id, name UNIQUE, unit, granularity_minutes, created_at)`
- `readings(time, metric_id, value, PRIMARY KEY (metric_id, time))` -> TimescaleDB hypertable on `time`.
- `baselines(metric_id, weekday 0-6, hour 0-23, median, mad, n_samples, updated_at, PRIMARY KEY (metric_id, weekday, hour))`
- `thresholds(metric_id PRIMARY KEY, k_multiplier DEFAULT 3.5, min_duration_points DEFAULT 1, updated_at)`
- `anomalies(anomaly_id, metric_id, start_time, end_time, observed, expected, deviation_pct, score, severity [low|medium|high], detectors text[], kind [spike|drop|level_shift|missing], explanation, narrative NULL, status [open|confirmed|false_positive] DEFAULT 'open', created_at, UNIQUE (metric_id, start_time, kind))`
  - Indexes: `(metric_id, start_time DESC)` and `(status)`.
- `feedback(feedback_id, anomaly_id, label, comment, created_at)`
- `suppressed_slots(metric_id, weekday, hour, reason, created_at, PRIMARY KEY (metric_id, weekday, hour))`
- `threshold_log(log_id, metric_id, old_k, new_k, reason, created_at)`
- `forecasts(metric_id, time, yhat, lower, upper, PRIMARY KEY (metric_id, time))`

---

## 5. Algorithms & Explainability Design
1. **Baseline (`baseline.py`)**:
   - Compute per `(weekday, hour)` median and MAD strictly from a training window excluding scored points (leakage-free).
   - MAD floor: `max(mad, 0.05 * abs(median), 1e-6)` (using `0.05 * median` as specified for non-negative metrics, guarded safely with `abs` and `1e-6`).
   - Slot fallback: if `< 4` samples in `(weekday, hour)`, fall back to hour-of-day `(hour)` median/MAD.
   - Cold-start check: require `>= 14` days of history in the training window, else return a cold-start status (`is_cold_start=True`, no scoring).
2. **Detector A — Robust Z-Score (`zscore.py`)**:
   - `z = (x - median) / (1.4826 * MAD_floored)`; flag when `|z| > k`; record direction (`spike` if positive, `drop` if negative).
3. **Detector B — STL Residual (`stl_residual.py`)**:
   - Decompose series with `statsmodels.tsa.seasonal.STL(..., period=24, robust=True)` (on baseline-normalized or regular-grid hourly series) and apply robust z-score to the residual.
4. **Detector C — Isolation Forest (`isolation.py`)**:
   - `sklearn.ensemble.IsolationForest(contamination=0.015, random_state=seed)` on features: `residual`, `rolling_mean_6`, `rolling_std_6`, `rate_of_change`, `hour`, `weekday`. Returns continuous anomaly score + binary flag.
5. **Detector D — Level Shift (`levelshift.py`)**:
   - Compute 6-point rolling mean of residual; flag when beyond `+- 2 * robust_sigma` for `>= 6` consecutive points.
6. **Missing Data (`missing.py`)**:
   - Detect gaps of `>= 2` consecutive expected timestamps (based on `granularity_minutes`) and emit `missing` anomaly windows.
7. **Ensemble (`ensemble.py`)**:
   - Alert on a point if `>= 2` of the 4 value detectors agree OR any single detector is extremely confident (`|z| > 2 * k`).
   - Suppress points falling in `suppressed_slots` unless extreme (`|z| > 2 * k`).
8. **Incident Merging (`incidents.py`)**:
   - Merge consecutive flagged points with gap tolerance = 1 timestamp step.
   - Severity: `high` if `score > 2*k` or `duration >= 4`; `medium` if `score > 1.5*k` or `duration >= 2`; else `low`.
   - Drop incidents shorter than `min_duration_points`.
9. **Holt-Winters Forecast (`forecast/holtwinters.py`)**:
   - `statsmodels.tsa.holtwinters.ExponentialSmoothing` with additive trend and `seasonal_periods=24` for next 24h (`yhat`, `lower`, `upper`).
10. **Feedback Tuner (`feedback/tuner.py`)**:
    - Nightly per metric over last 14 days of labelled feedback:
      - `>= 10` labelled alerts and FP rate `> 50%`: `k = min(6.0, k + 0.5)`
      - `>= 5` confirmed and FP rate `< 10%`: `k = max(2.5, k - 0.25)`
      - Any `(weekday, hour)` slot with `>= 3` false positives and `0` confirmed: insert into `suppressed_slots`.
    - Log every `k` change to `threshold_log`.
11. **Explanation Engine (`app/explain/`)**:
    - Layer 1 (`templates.py`): deterministic templates for `spike`, `drop`, `level_shift`, `missing`, plus optional SQL-backed historical context (e.g. "Largest drop in the last 30 days").
    - Layer 2 (`narrative.py` + `guard.py`): optional (`LLM_ENABLED=false` default), receives JSON facts only, verifies every numeric value & entity against facts, falls back silently on any error/timeout/guard violation.

---

## 6. Phases & Gates
- **Phase 0**: Repo setup, `pyproject.toml`, `.env.example`, `.gitignore`, `.pre-commit-config.yaml`, `Dockerfile`, `docker-compose.yml`, `app/config.py`, `app/logging_conf.py`, `app/main.py` with `/healthz`, `.github/workflows/ci.yml`, initial tests.
- **Phase 1**: `sql/init.sql`, SQLAlchemy ORM/repositories (`readings`, `anomalies`, `thresholds`, `baselines`), simulator (`app/simulator/generator.py`), API endpoints (`POST /metrics`, `GET /metrics`, `POST /ingest/{id}` JSON/CSV, `POST /simulate`), tests.
- **Phase 2**: Pure `baseline.py`, `zscore.py`, `incidents.py`, v1 `pipeline.py`, `POST /detect/{id}` (v1), `evaluation/matching.py`, `evaluation/run_benchmark.py` (v1), first Grafana provisioned datasource + dashboard panel. -> **GATE 1 (STOP for user review)**.
- **Phase 3**: `stl_residual.py`, `isolation.py`, `levelshift.py`, `missing.py`, `ensemble.py`, full `pipeline.py`, idempotent `/detect/{id}`, full benchmark (fixed-threshold baseline, individual detectors, ensemble, ablation).
- **Phase 4**: `app/explain/` (templates + optional guarded LLM narrative), `app/forecast/holtwinters.py`, endpoints (`GET /anomalies`, `GET /anomalies/{id}`, `GET /metrics/{id}/baseline`, `GET /metrics/{id}/health`, `GET /metrics/{id}/forecast`), full Grafana dashboards (Overview + Platform Health). -> **GATE 2 (STOP for user review)**.
- **Phase 5**: `POST /anomalies/{id}/feedback`, HTMX UI (`GET /ui/alerts` + templates), `feedback/tuner.py`, `scheduler.py` (`max_instances=1, coalesce=True`), `notify/telegram.py`, Prometheus `/metrics-prom`, `evaluation/feedback_experiment.py`.
- **Phase 6**: `evaluation/real_data.py`, 3-seed final benchmark (`evaluation/results.md`), >=80% coverage on `detection/`, `explain/`, `feedback/`, security & edge-case hardening, `README.md`, fresh-clone Docker test & demo script. -> **FINAL GATE**.
