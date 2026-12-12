"""Detection execution endpoint orchestrating ensemble, explanations, and forecast."""

import logging
import time
from datetime import timedelta

from fastapi import APIRouter, Body, Depends, HTTPException, status

from app.config import get_settings
from app.db import DbClient, get_db
from app.detection.pipeline import run_detection_pipeline
from app.explain.narrative import generate_guarded_narrative
from app.explain.templates import build_explanation_facts, render_template_explanation
from app.forecast.holtwinters import fit_holtwinters_forecast
from app.metrics_prom import (
    ANOMALIES_DETECTED_TOTAL,
    DETECTION_DURATION_SECONDS,
    DETECTION_RUNS_TOTAL,
    OPEN_ANOMALIES_GAUGE,
)
from app.notify.telegram import send_telegram_alert
from app.repositories.anomalies import AnomalyRepository
from app.repositories.baselines import BaselineRepository
from app.repositories.readings import MetricRepository
from app.repositories.thresholds import ThresholdRepository
from app.schemas import AnomalyOut, DetectRequest, DetectResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/detect", tags=["detect"])


@router.post("/{metric_id}", response_model=DetectResponse)
def detect_metric(
    metric_id: int,
    payload: DetectRequest = Body(default_factory=DetectRequest),
    db: DbClient = Depends(get_db),
) -> DetectResponse:
    """Run full ensemble detection, explain incidents, update forecast, and persist."""
    cfg = get_settings()
    metric_repo = MetricRepository(db)
    metric = metric_repo.get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )

    readings_df = metric_repo.get_readings_df(metric_id)
    if readings_df.empty:
        DETECTION_RUNS_TOTAL.labels(metric_name=metric.name, status="insufficient_data").inc()
        return DetectResponse(
            metric_id=metric_id,
            status="insufficient_data",
            message="No readings found for this metric.",
        )

    threshold_repo = ThresholdRepository(db)
    threshold = threshold_repo.get_or_create_threshold(metric_id)
    suppressed = threshold_repo.get_suppressed_slots(metric_id)

    max_time = readings_df["time"].max().to_pydatetime()
    min_time = readings_df["time"].min().to_pydatetime()
    min_train_end = min_time + timedelta(days=cfg.cold_start_min_days)
    requested_start = max_time - timedelta(days=payload.score_days)
    score_start = max(requested_start, min_train_end)

    t_start = time.perf_counter()
    result = run_detection_pipeline(
        readings_df=readings_df,
        k=float(threshold.k_multiplier),
        min_duration_points=int(threshold.min_duration_points),
        granularity_minutes=int(metric.granularity_minutes),
        score_start_time=score_start,
        cold_start_min_days=cfg.cold_start_min_days,
        suppressed_slots=suppressed,
        seed=payload.seed,
    )
    elapsed = time.perf_counter() - t_start
    DETECTION_DURATION_SECONDS.labels(metric_name=metric.name).observe(elapsed)
    DETECTION_RUNS_TOTAL.labels(metric_name=metric.name, status=result.status).inc()

    if result.baseline_model is not None and not result.baseline_model.is_cold_start:
        baseline_repo = BaselineRepository(db)
        slots = result.baseline_model.slot_table.to_dict(orient="records")
        baseline_repo.upsert_baselines(metric_id, slots)

    if result.status != "ok":
        return DetectResponse(
            metric_id=metric_id,
            status=result.status,
            message=result.message,
        )

    anomaly_repo = AnomalyRepository(db)
    rows_to_upsert = []
    for inc in result.incidents:
        prior_max = anomaly_repo.get_max_abs_deviation_last_days(
            metric_id=metric_id,
            kind=inc.kind,
            reference_time=inc.start_time,
        )
        facts = build_explanation_facts(
            metric_name=metric.name,
            unit=metric.unit,
            kind=inc.kind,
            start_time=inc.start_time,
            end_time=inc.end_time,
            observed=inc.observed,
            expected=inc.expected,
            deviation_pct=inc.deviation_pct,
            duration_points=inc.duration_points,
            granularity_minutes=int(metric.granularity_minutes),
            detectors=inc.detectors,
            severity=inc.severity,
            score=inc.score,
            prior_max_abs_dev=prior_max,
        )
        explanation = render_template_explanation(facts)
        narrative = generate_guarded_narrative(facts, settings=cfg)

        rows_to_upsert.append(
            {
                "metric_id": metric_id,
                "start_time": inc.start_time,
                "end_time": inc.end_time,
                "observed": inc.observed,
                "expected": inc.expected,
                "deviation_pct": inc.deviation_pct,
                "score": inc.score,
                "severity": inc.severity,
                "detectors": inc.detectors,
                "kind": inc.kind,
                "explanation": explanation,
                "narrative": narrative,
            }
        )
        ANOMALIES_DETECTED_TOTAL.labels(
            metric_name=metric.name, kind=inc.kind, severity=inc.severity
        ).inc()
        if inc.severity == "high":
            send_telegram_alert(f"[HIGH] {explanation}", settings=cfg)

    saved = anomaly_repo.upsert_anomalies(rows_to_upsert)
    OPEN_ANOMALIES_GAUGE.labels(metric_name=metric.name).set(
        anomaly_repo.count_open_anomalies(metric_id)
    )

    # Refresh 24-hour Holt-Winters forecast band in background of detection run.
    try:
        fc_points = fit_holtwinters_forecast(
            readings_df,
            horizon_steps=24,
            seasonal_periods=24,
            granularity_minutes=int(metric.granularity_minutes),
        )
        anomaly_repo.upsert_forecasts(
            metric_id,
            [
                {"time": p.time, "yhat": p.yhat, "lower": p.lower, "upper": p.upper}
                for p in fc_points
            ],
        )
    except Exception as exc:
        logger.debug("Forecast update skipped", extra={"metric_id": metric_id, "reason": str(exc)})

    return DetectResponse(
        metric_id=metric_id,
        status="ok",
        message=result.message,
        points_scored=len(result.scored_df),
        incidents_detected=len(saved),
        anomalies=[AnomalyOut.model_validate(a) for a in saved],
    )
