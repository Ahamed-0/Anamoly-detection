# Time-Series Anomaly Platform with Explainable Alerts

A time-series observability platform that ingests metrics into **Firebase Cloud Firestore (Spark free plan)**, learns leakage-free `(weekday, hour)` seasonal baselines, detects anomalies using a 4-detector ensemble + missing-gap detector, explains incidents in plain English (deterministic Layer 1 + optional guarded LLM Layer 2), generates 24-hour Holt-Winters forecast bands, surfaces interactive HTMX alert triage, and adapts sensitivity automatically from operator feedback.

---

## Problem Statement
Static global thresholds (`mean ± 3 std`) fail on real-world operational time series because daily and weekly cycles inflate global variance—missing subtle off-peak incidents while flooding operators with false alerts during expected peaks or maintenance windows. Furthermore, raw anomaly scores without context force engineers to manually inspect charts to understand *what changed*, *by how much*, and *which detectors agreed*.

This platform addresses all three challenges:
1. **Seasonal & Multi-Signal Detection**: Combines `(weekday, hour)` robust MAD z-scores, STL residuals, Isolation Forest, sustained level-shift detection, and missing-data gap detection.
2. **Explainable Alerts**: Produces deterministic, auditable explanations backed by historical comparisons (plus an optional, strictly guarded LLM narrative layer).
3. **Closed-Loop Adaptation**: Operators confirm or mark false positives via API or HTMX UI, and a nightly feedback tuner adjusts `k_multiplier` and suppresses chronically noisy `(weekday, hour)` slots.

---

## Architecture

```mermaid
flowchart LR
    Ingest["POST /ingest/{id} (JSON / CSV) & /simulate"] --> DB[(Firebase Cloud Firestore - Spark Free Plan)]
    Scheduler["APScheduler (max_instances=1, coalesce=True)"] --> Orchestrator["Detection & Forecast Orchestrator"]
    API["POST /detect/{id}"] --> Orchestrator
    DB --> Orchestrator

    subgraph PureDetection ["Pure Detection Core (app/detection/ - No DB / No Global State)"]
        Baseline["Baseline (weekday, hour) Median + MAD"] --> DetA["A: Robust Z-Score"]
        Baseline --> DetB["B: STL Residual (period=24)"]
        Baseline --> DetC["C: Isolation Forest (6 features)"]
        Baseline --> DetD["D: Level Shift (6-pt rolling mean)"]
        DetA & DetB & DetC & DetD --> Ensemble["Ensemble Voter (>=2 votes or |z|>2k)"]
        Gap["E: Missing Gap (>=2 steps)"] --> Incidents["Incident Merger + Severity"]
        Ensemble --> Incidents
    end

    Orchestrator --> PureDetection
    Incidents --> Explain["Layer 1 Templates + Optional Guarded Layer 2 LLM"]
    Orchestrator --> Forecast["Holt-Winters 24h Forecast Band"]
    Explain --> DB
    Forecast --> DB
    Orchestrator --> Telegram["Telegram Notifier (Optional)"]

    DB --> HTMX["HTMX Alerts Triage UI (/ui/alerts)"]
    HTMX --> Feedback["POST /anomalies/{id}/feedback"]
    Feedback --> Tuner["Nightly Feedback Tuner -> thresholds & suppressed_slots"]
    Tuner --> DB
    API_Prom["GET /metrics-prom"] --> Prom["Prometheus Metrics"]
```

### Firebase Free Plan (Spark) Design
To stay comfortably within Cloud Firestore's free Spark plan limits (1 GiB storage, 50,000 reads/day, 20,000 writes/day):
- **Daily Reading Buckets**: Readings are packed into one document per UTC day (`metrics/{metric_id}/reading_buckets/{YYYY-MM-DD}`), reducing 90 days of hourly data from 2,160 document operations down to 90.
- **Single-Doc Baselines & Forecasts**: All 168 `(weekday, hour)` baseline slots and all 24 forecast horizon points are each stored in a single metric state document (`metrics/{metric_id}/state/baselines` and `metrics/{metric_id}/state/forecasts`).
- **Zero Composite Indexes Required**: Queries use single-field filters/collections so a brand-new Firebase project works immediately without manual index deployment.

---

## Quickstart (Firebase Free Plan)

1. **Create a Firebase project (Spark free plan)**:
   - Open the Firebase Console, create a project on the free **Spark** plan, and enable **Cloud Firestore**.
   - Under **Project Settings → Service Accounts**, generate a private key JSON file (e.g. `firebase-key.json`, which is gitignored).
2. **Install dependencies and configure `.env`**:
   ```bash
   cp .env.example .env
   uv venv .venv
   uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
   ```
   Set in `.env`:
   ```env
   FIREBASE_PROJECT_ID=your-firebase-project-id
   FIREBASE_CREDENTIALS_PATH=firebase-key.json
   ```
   *(Or set `FIREBASE_USE_IN_MEMORY=true` in `.env` to run locally without Firebase credentials.)*
3. **Start the API server**:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
4. **Verify endpoints**:
   - Interactive Firebase Dashboard: `http://localhost:8000/ui/dashboard` (or `http://localhost:8000/`)
   - HTMX Alerts Triage UI: `http://localhost:8000/ui/alerts`
   - API docs (Swagger): `http://localhost:8000/docs`
   - Prometheus metrics: `http://localhost:8000/metrics-prom`

### Local Tests & Demo (Offline In-Memory Firestore)
```bash
pytest --cov=app/detection --cov=app/explain --cov=app/feedback --cov-report=term-missing
python scripts/demo.py
```

---

## API Examples

```bash
# 1. Health check
curl http://localhost:8000/healthz

# 2. Simulate 90 days of hourly web_traffic with 16 injected anomalies
curl -X POST http://localhost:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"profile":"web_traffic","days":90,"seed":42,"n_anomalies":16}'

# 3. Run full ensemble detection + explanations + 24h Holt-Winters forecast
curl -X POST http://localhost:8000/detect/1 \
  -H "Content-Type: application/json" \
  -d '{"score_days":30,"seed":42}'

# 4. List high-severity open anomalies
curl "http://localhost:8000/anomalies?metric_id=1&severity=high&status=open"

# 5. Submit operator feedback
curl -X POST http://localhost:8000/anomalies/1/feedback \
  -H "Content-Type: application/json" \
  -d '{"label":"confirmed","comment":"Marketing campaign spike"}'
```

---

## Measured Evaluation Results (`evaluation/results.md`)

Evaluated across 3 seeds (`42`, `101`, `202`) on 90-day synthetic `web_traffic` (event-level 1-to-1 matching, 1-hour boundary tolerance):

| Method | Precision | Recall | F1 | Mean Delay (h) | Alerts / Day |
|---|---:|---:|---:|---:|---:|
| Fixed Baseline (`mean ± 3 std`) | 1.000 ± 0.000 | 0.104 ± 0.029 | 0.187 ± 0.049 | 0.000 | 0.023 |
| Detector A: Robust Z-Score | 0.790 ± 0.059 | 0.708 ± 0.059 | 0.747 ± 0.058 | 1.111 | 0.199 |
| Detector B: STL Residual | 0.866 ± 0.047 | 0.542 ± 0.059 | 0.665 ± 0.054 | 0.167 | 0.139 |
| Detector C: Isolation Forest | 0.487 ± 0.125 | 0.583 ± 0.029 | 0.523 ± 0.089 | 0.200 | 0.287 |
| Detector D: Level Shift | 0.282 ± 0.109 | 0.167 ± 0.078 | 0.201 ± 0.078 | 0.000 | 0.134 |
| Detector E: Missing Gap | 1.000 ± 0.000 | 0.250 ± 0.000 | 0.400 ± 0.000 | 0.000 | 0.056 |
| **Full Ensemble (4 value + missing)** | **0.805 ± 0.077** | **0.917 ± 0.029** | **0.856 ± 0.057** | **0.627** | **0.255** |
| **Ensemble (`k=2.6`, after feedback tuning)** | **0.735 ± 0.059** | **0.958 ± 0.030** | **0.830 ± 0.043** | — | — |

See [evaluation/results.md](evaluation/results.md) for full leave-one-out ablation, feedback tuner before/after metrics (`FP rate 0.377 -> 0.265`), and Numenta Anomaly Benchmark (`nyc_taxi.csv`) validation (`Recall = 1.000`, `Precision = 0.086`).

---

## Known Limitations
1. **Calendar Holidays**: Standard `(weekday, hour)` slots do not model public holidays (observed in the NAB `nyc_taxi` validation where Thanksgiving/Christmas/New Year's fire alerts).
2. **Cold-Start Requirement**: Metrics require at least 14 days of historical readings before seasonal detection activates.
3. **Level-Shift Precision Trade-off**: As shown in ablation, `level-shift` slightly increases false positives when co-firing with Isolation Forest on local fluctuations, trading precision for sustained-shift recall.
4. **Hourly Resampling for Non-Hourly Series**: Default STL (`period=24`) and Holt-Winters (`seasonal_periods=24`) assume hourly granularity unless configured otherwise.
