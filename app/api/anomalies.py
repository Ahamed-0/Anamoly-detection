"""Anomaly listing and detail API endpoints."""

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.db import DbClient, get_db
from app.repositories.anomalies import AnomalyRepository
from app.schemas import AnomalyListResponse, AnomalyOut

router = APIRouter(prefix="/anomalies", tags=["anomalies"])


@router.get("", response_model=AnomalyListResponse)
def list_anomalies(
    metric_id: int | None = Query(default=None),
    status_filter: Literal["open", "confirmed", "false_positive"] | None = Query(
        default=None, alias="status"
    ),
    severity: Literal["low", "medium", "high"] | None = Query(default=None),
    from_time: datetime | None = Query(default=None, alias="from"),
    to_time: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: DbClient = Depends(get_db),
) -> AnomalyListResponse:
    """List detected anomalies with filters and pagination."""
    repo = AnomalyRepository(db)
    items, total = repo.list_anomalies(
        metric_id=metric_id,
        status=status_filter,
        severity=severity,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
        offset=offset,
    )
    return AnomalyListResponse(
        items=[AnomalyOut.model_validate(a) for a in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{anomaly_id}", response_model=AnomalyOut)
def get_anomaly(anomaly_id: int, db: DbClient = Depends(get_db)) -> AnomalyOut:
    """Fetch a single anomaly incident by ID."""
    repo = AnomalyRepository(db)
    anomaly = repo.get_anomaly(anomaly_id)
    if anomaly is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Anomaly {anomaly_id} not found.",
        )
    return AnomalyOut.model_validate(anomaly)
