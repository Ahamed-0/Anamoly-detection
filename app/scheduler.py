"""APScheduler background jobs for periodic detection and nightly feedback tuning."""

import logging
from datetime import UTC, datetime, timedelta

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from app.config import Settings, get_settings
from app.db import get_firestore_client
from app.detection.pipeline import run_detection_pipeline
from app.explain.narrative import generate_guarded_narrative
from app.explain.templates import build_explanation_facts, render_template_explanation
from app.feedback.tuner import tune_all_metrics
from app.forecast.holtwinters import fit_holtwinters_forecast
from app.metrics_prom import (
    ANOMALIES_DETECTED_TOTAL,
    DETECTION_RUNS_TOTAL,
    OPEN_ANOMALIES_GAUGE,
)
from app.notify.telegram import send_telegram_alert
from app.repositories.anomalies import AnomalyRepository
from app.repositories.baselines import BaselineRepository
from app.repositories.readings import MetricRepository
from app.repositories.thresholds import ThresholdRepository

logger = logging.getLogger(__name__)


def run_periodic_detection_job() -> None:
    """Execute detection + forecast + Telegram notification across all metrics."""
    cfg = get_settings()
    db = get_firestore_client()
    try:
        metric_repo = MetricRepository(db)
        anomaly_repo = AnomalyRepository(db)
        baseline_repo = BaselineRepository(db)
        threshold_repo = ThresholdRepository(db)

        metrics, _ = metric_repo.list_metrics(limit=1000, offset=0)
        for metric in metrics:
            df = metric_repo.get_readings_df(metric.metric_id)
            if df.empty:
                continue
            threshold = threshold_repo.get_or_create_threshold(metric.metric_id)
            suppressed = threshold_repo.get_suppressed_slots(metric.metric_id)
            max_time = df["time"].max().to_pydatetime()
            min_time = df["time"].min().to_pydatetime()
            score_start = max(
                max_time - timedelta(days=7),
                min_time + timedelta(days=cfg.cold_start_min_days),
            )

            res = run_detection_pipeline(
                readings_df=df,
                k=float(threshold.k_multiplier),
                min_duration_points=int(threshold.min_duration_points),
                granularity_minutes=int(metric.granularity_minutes),
                score_start_time=score_start,
                cold_start_min_days=cfg.cold_start_min_days,
                suppressed_slots=suppressed,
                seed=cfg.default_seed,
            )
            DETECTION_RUNS_TOTAL.labels(metric_name=metric.name, status=res.status).inc()

            if res.baseline_model is not None and not res.baseline_model.is_cold_start:
                baseline_repo.upsert_baselines(
                    metric.metric_id, res.baseline_model.slot_table.to_dict(orient="records")
                )

            if res.status == "ok" and res.incidents:
                rows = []
                for inc in res.incidents:
                    prior_max = anomaly_repo.get_max_abs_deviation_last_days(
                        metric_id=metric.metric_id,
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
                        granularity_minutes=metric.granularity_minutes,
                        detectors=inc.detectors,
                        severity=inc.severity,
                        score=inc.score,
                        prior_max_abs_dev=prior_max,
                    )
                    explanation = render_template_explanation(facts)
                    narrative = generate_guarded_narrative(facts, settings=cfg)
                    rows.append(
                        {
                            "metric_id": metric.metric_id,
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
                    if inc.severity in ("high", "medium"):
                        send_telegram_alert(f"[{inc.severity.upper()}] {explanation}", settings=cfg)

                anomaly_repo.upsert_anomalies(rows)

            OPEN_ANOMALIES_GAUGE.labels(metric_name=metric.name).set(
                anomaly_repo.count_open_anomalies(metric.metric_id)
            )

            try:
                fc_points = fit_holtwinters_forecast(
                    df,
                    horizon_steps=24,
                    seasonal_periods=24,
                    granularity_minutes=metric.granularity_minutes,
                )
                anomaly_repo.upsert_forecasts(
                    metric.metric_id,
                    [
                        {
                            "time": p.time,
                            "yhat": p.yhat,
                            "lower": p.lower,
                            "upper": p.upper,
                        }
                        for p in fc_points
                    ],
                )
            except Exception as fc_exc:
                logger.debug(
                    "Skipping Holt-Winters forecast update",
                    extra={"metric_id": metric.metric_id, "reason": str(fc_exc)},
                )
    except Exception as exc:
        logger.exception("Scheduled detection job failed", extra={"error": str(exc)})


def run_nightly_feedback_tuner_job() -> None:
    """Execute nightly feedback tuner across all metrics."""
    db = get_firestore_client()
    try:
        decisions = tune_all_metrics(db=db, lookback_days=14, now=datetime.now(UTC))
        logger.info("Nightly feedback tuner completed", extra={"metrics_tuned": len(decisions)})
    except Exception as exc:
        logger.exception("Nightly feedback tuner job failed", extra={"error": str(exc)})


def create_scheduler(settings: Settings | None = None) -> BackgroundScheduler:
    """Build APScheduler instance with max_instances=1 and coalesce=True."""
    cfg = settings or get_settings()
    scheduler = BackgroundScheduler(
        timezone="UTC",
        job_defaults={"max_instances": 1, "coalesce": True},
    )
    scheduler.add_job(
        run_periodic_detection_job,
        trigger=IntervalTrigger(minutes=cfg.detection_interval_minutes),
        id="periodic_detection",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    scheduler.add_job(
        run_nightly_feedback_tuner_job,
        trigger=CronTrigger(hour=cfg.tuner_cron_hour, minute=0),
        id="nightly_feedback_tuner",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    return scheduler
