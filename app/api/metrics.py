"""Metric registration, listing, baseline, health, and forecast endpoints."""

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.config import get_settings
from app.db import DbClient, get_db
from app.forecast.holtwinters import fit_holtwinters_forecast
from app.repositories.anomalies import AnomalyRepository
from app.repositories.baselines import BaselineRepository
from app.repositories.readings import MetricRepository
from app.repositories.thresholds import ThresholdRepository
from app.schemas import (
    BaselineSlotOut,
    ForecastPointOut,
    MetricCreate,
    MetricHealthOut,
    MetricListResponse,
    MetricOut,
    ReadingPoint,
    ThresholdLogOut,
)

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.post("", response_model=MetricOut, status_code=status.HTTP_201_CREATED)
def create_metric(payload: MetricCreate, db: DbClient = Depends(get_db)) -> MetricOut:
    """Register a new time-series metric."""
    repo = MetricRepository(db)
    if repo.get_metric_by_name(payload.name) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Metric with name '{payload.name}' already exists.",
        )
    metric = repo.create_metric(
        name=payload.name,
        unit=payload.unit,
        granularity_minutes=payload.granularity_minutes,
    )
    return MetricOut.model_validate(metric)


@router.get("", response_model=MetricListResponse)
def list_metrics(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: DbClient = Depends(get_db),
) -> MetricListResponse:
    """List registered metrics with pagination."""
    repo = MetricRepository(db)
    items, total = repo.list_metrics(limit=limit, offset=offset)
    return MetricListResponse(
        items=[MetricOut.model_validate(m) for m in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{metric_id}/baseline", response_model=list[BaselineSlotOut])
def get_metric_baseline(
    metric_id: int,
    db: DbClient = Depends(get_db),
) -> list[BaselineSlotOut]:
    """Return learned (weekday, hour) baseline slots for a metric."""
    metric = MetricRepository(db).get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )
    slots = BaselineRepository(db).get_baselines(metric_id)
    return [BaselineSlotOut.model_validate(s) for s in slots]


@router.get("/{metric_id}/health", response_model=MetricHealthOut)
def get_metric_health(
    metric_id: int,
    db: DbClient = Depends(get_db),
) -> MetricHealthOut:
    """Return data freshness, cold-start readiness, open alerts, and threshold config."""
    cfg = get_settings()
    metric_repo = MetricRepository(db)
    metric = metric_repo.get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )

    total_readings, earliest, latest = metric_repo.get_reading_stats(metric_id)
    now = datetime.now(UTC)
    freshness_minutes: float | None = None
    if latest is not None:
        latest_utc = latest.replace(tzinfo=UTC) if latest.tzinfo is None else latest.astimezone(UTC)
        freshness_minutes = round((now - latest_utc).total_seconds() / 60.0, 2)

    cold_start_ready = False
    if earliest is not None and latest is not None:
        e_utc = (
            earliest.replace(tzinfo=UTC) if earliest.tzinfo is None else earliest.astimezone(UTC)
        )
        l_utc = latest.replace(tzinfo=UTC) if latest.tzinfo is None else latest.astimezone(UTC)
        cold_start_ready = (l_utc - e_utc).total_seconds() >= cfg.cold_start_min_days * 86400.0

    threshold = ThresholdRepository(db).get_or_create_threshold(metric_id)
    open_anomalies = AnomalyRepository(db).count_open_anomalies(metric_id)

    return MetricHealthOut(
        metric_id=metric.metric_id,
        name=metric.name,
        total_readings=total_readings,
        latest_reading_time=latest,
        freshness_minutes=freshness_minutes,
        open_anomalies=open_anomalies,
        k_multiplier=float(threshold.k_multiplier),
        min_duration_points=int(threshold.min_duration_points),
        cold_start_ready=cold_start_ready,
    )


@router.get("/{metric_id}/forecast", response_model=list[ForecastPointOut])
def get_metric_forecast(
    metric_id: int,
    refresh: bool = Query(default=False),
    db: DbClient = Depends(get_db),
) -> list[ForecastPointOut]:
    """Return 24-hour Holt-Winters forecast band (computing if missing or refresh=true)."""
    metric_repo = MetricRepository(db)
    metric = metric_repo.get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )

    anomaly_repo = AnomalyRepository(db)
    stored = anomaly_repo.get_forecasts(metric_id)
    if stored and not refresh:
        return [ForecastPointOut.model_validate(p) for p in stored]

    df = metric_repo.get_readings_df(metric_id)
    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot compute forecast: metric has no readings.",
        )

    try:
        points = fit_holtwinters_forecast(
            df,
            horizon_steps=24,
            seasonal_periods=24,
            granularity_minutes=metric.granularity_minutes,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    anomaly_repo.upsert_forecasts(
        metric_id,
        [{"time": p.time, "yhat": p.yhat, "lower": p.lower, "upper": p.upper} for p in points],
    )
    stored = anomaly_repo.get_forecasts(metric_id)
    return [ForecastPointOut.model_validate(p) for p in stored]


@router.get("/{metric_id}/readings", response_model=list[ReadingPoint])
def get_metric_readings(
    metric_id: int,
    days: int = Query(default=14, ge=1, le=365),
    limit: int = Query(default=500, ge=1, le=5000),
    db: DbClient = Depends(get_db),
) -> list[ReadingPoint]:
    """Return recent readings for a metric ordered chronologically for dashboard charts."""
    metric_repo = MetricRepository(db)
    metric = metric_repo.get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )

    _, _, latest = metric_repo.get_reading_stats(metric_id)
    if latest is None:
        return []
    start_time = latest - timedelta(days=days)
    df = metric_repo.get_readings_df(metric_id, start_time=start_time, end_time=latest)
    if df.empty:
        return []
    if len(df) > limit:
        df = df.iloc[-limit:]
    return [
        ReadingPoint(time=row.time.to_pydatetime(), value=float(row.value))
        for row in df.itertuples(index=False)
    ]


@router.get("/{metric_id}/threshold-logs", response_model=list[ThresholdLogOut])
def get_metric_threshold_logs(
    metric_id: int,
    db: DbClient = Depends(get_db),
) -> list[ThresholdLogOut]:
    """Return adaptive threshold tuning audit logs for a metric."""
    metric = MetricRepository(db).get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )
    logs = ThresholdRepository(db).get_threshold_logs(metric_id)
    return [ThresholdLogOut.model_validate(entry) for entry in logs]
