"""Time-series reading ingestion API endpoint (JSON or CSV)."""

import math
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError

from app.db import DbClient, get_db
from app.metrics_prom import INGEST_POINTS_TOTAL
from app.repositories.readings import MetricRepository
from app.schemas import IngestReadingsRequest, IngestResponse
from app.simulator.generator import load_readings_from_csv_bytes

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/{metric_id}", response_model=IngestResponse)
async def ingest_readings(
    metric_id: int,
    request: Request,
    db: DbClient = Depends(get_db),
) -> IngestResponse:
    """Ingest readings for a metric from JSON or CSV payload."""
    repo = MetricRepository(db)
    metric = repo.get_metric(metric_id)
    if metric is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Metric {metric_id} not found.",
        )

    content_type = request.headers.get("content-type", "").lower()
    raw_body = await request.body()
    if not raw_body.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body is empty.",
        )

    points: list[tuple[datetime, float]]
    if "text/csv" in content_type or "application/csv" in content_type:
        try:
            points = load_readings_from_csv_bytes(raw_body)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
    elif "multipart/form-data" in content_type:
        form = await request.form()
        file_obj = form.get("file")
        if file_obj is None or not hasattr(file_obj, "read"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Multipart upload must include a 'file' field.",
            )
        file_bytes = await file_obj.read()
        try:
            points = load_readings_from_csv_bytes(file_bytes)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
    else:
        try:
            payload = IngestReadingsRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=exc.errors(),
            ) from exc
        points = []
        for item in payload.readings:
            if math.isnan(item.value) or math.isinf(item.value):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Reading values must be finite numbers.",
                )
            points.append((item.time, item.value))

    count = repo.upsert_readings(metric_id=metric_id, points=points)
    INGEST_POINTS_TOTAL.labels(metric_name=metric.name).inc(count)
    return IngestResponse(metric_id=metric_id, ingested_count=count)
