"""Feedback submission endpoint for confirming or marking false-positive anomalies."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.db import DbClient, get_db
from app.metrics_prom import FEEDBACK_SUBMITTED_TOTAL, OPEN_ANOMALIES_GAUGE
from app.repositories.anomalies import AnomalyRepository
from app.repositories.readings import MetricRepository
from app.schemas import FeedbackCreate, FeedbackOut

router = APIRouter(prefix="/anomalies", tags=["feedback"])


@router.post(
    "/{anomaly_id}/feedback", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED
)
def submit_feedback(
    anomaly_id: int,
    payload: FeedbackCreate,
    db: DbClient = Depends(get_db),
) -> FeedbackOut:
    """Record operator feedback (confirmed or false_positive) and update anomaly status."""
    repo = AnomalyRepository(db)
    result = repo.add_feedback(
        anomaly_id=anomaly_id,
        label=payload.label,
        comment=payload.comment,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Anomaly {anomaly_id} not found.",
        )
    fb, anomaly = result
    FEEDBACK_SUBMITTED_TOTAL.labels(label=payload.label).inc()

    metric = MetricRepository(db).get_metric(anomaly.metric_id)
    if metric is not None:
        OPEN_ANOMALIES_GAUGE.labels(metric_name=metric.name).set(
            repo.count_open_anomalies(metric.metric_id)
        )

    return FeedbackOut.model_validate(fb)
