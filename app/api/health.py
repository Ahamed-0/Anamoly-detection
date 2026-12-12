"""Health check and Prometheus metrics endpoints."""

from datetime import UTC, datetime

from fastapi import APIRouter, Response
from pydantic import BaseModel

from app.metrics_prom import render_prometheus_metrics

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Response model for service health check."""

    status: str
    timestamp: datetime


@router.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Return service liveness status."""
    return HealthResponse(status="ok", timestamp=datetime.now(UTC))


@router.get("/metrics-prom")
def prometheus_metrics() -> Response:
    """Expose Prometheus metrics in text exposition format."""
    payload, content_type = render_prometheus_metrics()
    return Response(content=payload, media_type=content_type)
