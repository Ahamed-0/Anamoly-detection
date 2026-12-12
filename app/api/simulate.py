"""Synthetic data simulation endpoint."""

from pathlib import Path

from fastapi import APIRouter, Depends

from app.db import DbClient, get_db
from app.repositories.readings import MetricRepository
from app.schemas import SimulateRequest, SimulateResponse
from app.simulator.generator import (
    PROFILES,
    default_start_for_days,
    generate_synthetic_series,
    to_reading_tuples,
)

router = APIRouter(prefix="/simulate", tags=["simulate"])


@router.post("", response_model=SimulateResponse)
def simulate_metric(payload: SimulateRequest, db: DbClient = Depends(get_db)) -> SimulateResponse:
    """Generate a synthetic time series with labelled anomalies and ingest it into DB."""
    repo = MetricRepository(db)
    target_name = payload.metric_name or f"{payload.profile}_seed_{payload.seed}"
    profile = PROFILES[payload.profile]

    metric = repo.get_metric_by_name(target_name)
    if metric is None:
        metric = repo.create_metric(
            name=target_name,
            unit=profile.unit,
            granularity_minutes=60,
        )

    gt_dir = Path("evaluation") if payload.write_ground_truth else None
    sim = generate_synthetic_series(
        profile_name=payload.profile,
        days=payload.days,
        seed=payload.seed,
        n_anomalies=payload.n_anomalies,
        start_time=default_start_for_days(payload.days),
        metric_name=target_name,
        ground_truth_dir=gt_dir,
    )
    points = to_reading_tuples(sim.readings_df)
    ingested = repo.upsert_readings(metric.metric_id, points)
    gt_path = (
        str(Path("evaluation") / f"ground_truth_{payload.seed}.csv")
        if payload.write_ground_truth
        else None
    )

    return SimulateResponse(
        metric_id=metric.metric_id,
        metric_name=metric.name,
        profile=payload.profile,
        seed=payload.seed,
        points_ingested=ingested,
        injected_anomalies=len(sim.ground_truth_df),
        ground_truth_path=gt_path,
    )
