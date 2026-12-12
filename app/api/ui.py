"""HTMX alert triage UI and Firebase-powered interactive dashboard endpoints."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.config import get_settings
from app.db import DbClient, get_db
from app.metrics_prom import FEEDBACK_SUBMITTED_TOTAL, OPEN_ANOMALIES_GAUGE
from app.repositories.anomalies import AnomalyRepository
from app.repositories.readings import MetricRepository

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(prefix="/ui", tags=["ui"])


@router.get("/dashboard", response_class=HTMLResponse)
def ui_dashboard_page(
    request: Request,
    metric_id: int | None = Query(default=None),
    db: DbClient = Depends(get_db),
) -> HTMLResponse:
    """Render the interactive Firebase-backed observability dashboard."""
    cfg = get_settings()
    metrics, _ = MetricRepository(db).list_metrics(limit=200, offset=0)
    selected_id = metric_id
    if selected_id is None and metrics:
        selected_id = metrics[0].metric_id

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "active_page": "dashboard",
            "metrics": metrics,
            "selected_metric_id": selected_id,
            "firebase_config": cfg.firebase_web_config(),
            "firebase_mode": "in-memory" if cfg.firebase_use_in_memory else "cloud-firestore",
        },
    )


@router.get("/alerts", response_class=HTMLResponse)
def ui_alerts_page(
    request: Request,
    metric_id: int | None = Query(default=None),
    status_filter: Literal["open", "confirmed", "false_positive"] | None = Query(
        default=None, alias="status"
    ),
    severity: Literal["low", "medium", "high"] | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: DbClient = Depends(get_db),
) -> HTMLResponse:
    """Render the interactive HTMX alerts triage table."""
    cfg = get_settings()
    anomaly_repo = AnomalyRepository(db)
    metric_repo = MetricRepository(db)
    anomalies, total = anomaly_repo.list_anomalies(
        metric_id=metric_id,
        status=status_filter,
        severity=severity,
        limit=limit,
        offset=offset,
    )
    metrics, _ = metric_repo.list_metrics(limit=500, offset=0)
    metric_names = {m.metric_id: m.name for m in metrics}

    return templates.TemplateResponse(
        request=request,
        name="alerts.html",
        context={
            "active_page": "alerts",
            "firebase_project_id": cfg.firebase_project_id,
            "anomalies": anomalies,
            "total": total,
            "metrics": metrics,
            "metric_names": metric_names,
            "selected_metric_id": metric_id,
            "selected_status": status_filter or "",
            "selected_severity": severity or "",
        },
    )


@router.post("/alerts/{anomaly_id}/feedback", response_class=HTMLResponse)
def ui_submit_feedback(
    request: Request,
    anomaly_id: int,
    label: Literal["confirmed", "false_positive"] = Form(...),
    db: DbClient = Depends(get_db),
) -> HTMLResponse:
    """Handle HTMX feedback action and return updated table row partial."""
    anomaly_repo = AnomalyRepository(db)
    result = anomaly_repo.add_feedback(anomaly_id=anomaly_id, label=label, comment="via HTMX UI")
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Anomaly {anomaly_id} not found.",
        )
    _, anomaly = result
    FEEDBACK_SUBMITTED_TOTAL.labels(label=label).inc()

    metric = MetricRepository(db).get_metric(anomaly.metric_id)
    metric_name = metric.name if metric is not None else str(anomaly.metric_id)
    if metric is not None:
        OPEN_ANOMALIES_GAUGE.labels(metric_name=metric.name).set(
            anomaly_repo.count_open_anomalies(metric.metric_id)
        )

    return templates.TemplateResponse(
        request=request,
        name="_alert_row.html",
        context={
            "anomaly": anomaly,
            "metric_name": metric_name,
        },
    )


def root_redirect() -> RedirectResponse:
    """Redirect root URL to the interactive dashboard."""
    return RedirectResponse(url="/ui/dashboard", status_code=status.HTTP_307_TEMPORARY_REDIRECT)
