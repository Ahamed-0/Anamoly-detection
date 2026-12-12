"""Pydantic v2 request and response schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MetricCreate(BaseModel):
    """Request body to register a new metric."""

    name: str = Field(..., min_length=1, max_length=128)
    unit: str = Field(default="", max_length=32)
    granularity_minutes: int = Field(default=60, ge=1, le=1440)


class MetricOut(BaseModel):
    """Serialized metric representation."""

    model_config = ConfigDict(from_attributes=True)

    metric_id: int
    name: str
    unit: str
    granularity_minutes: int
    created_at: datetime


class MetricListResponse(BaseModel):
    """Paginated list of metrics."""

    items: list[MetricOut]
    total: int
    limit: int
    offset: int


class ReadingPoint(BaseModel):
    """Single timestamped reading value."""

    time: datetime
    value: float


class IngestReadingsRequest(BaseModel):
    """JSON payload for ingesting readings."""

    readings: list[ReadingPoint] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    """Result summary for readings ingestion."""

    metric_id: int
    ingested_count: int


class SimulateRequest(BaseModel):
    """Request payload to generate and ingest synthetic metric data."""

    profile: Literal["web_traffic", "orders", "sensor_temperature"] = "web_traffic"
    metric_name: str | None = Field(default=None, min_length=1, max_length=128)
    days: int = Field(default=90, ge=1, le=365)
    seed: int = Field(default=42, ge=0)
    n_anomalies: int = Field(default=16, ge=0, le=50)
    write_ground_truth: bool = True


class SimulateResponse(BaseModel):
    """Result summary for synthetic simulation."""

    metric_id: int
    metric_name: str
    profile: str
    seed: int
    points_ingested: int
    injected_anomalies: int
    ground_truth_path: str | None = None


class DetectRequest(BaseModel):
    """Optional parameters for triggering detection on a metric."""

    score_days: int = Field(default=30, ge=1, le=365)
    seed: int = Field(default=42, ge=0)


class AnomalyOut(BaseModel):
    """Serialized anomaly incident."""

    model_config = ConfigDict(from_attributes=True)

    anomaly_id: int
    metric_id: int
    start_time: datetime
    end_time: datetime
    observed: float | None
    expected: float | None
    deviation_pct: float | None
    score: float
    severity: Literal["low", "medium", "high"]
    detectors: list[str]
    kind: Literal["spike", "drop", "level_shift", "missing"]
    explanation: str
    narrative: str | None
    status: Literal["open", "confirmed", "false_positive"]
    created_at: datetime


class AnomalyListResponse(BaseModel):
    """Paginated list of anomalies."""

    items: list[AnomalyOut]
    total: int
    limit: int
    offset: int


class DetectResponse(BaseModel):
    """Result summary for POST /detect/{id}."""

    metric_id: int
    status: Literal["ok", "cold_start", "insufficient_data"]
    message: str
    points_scored: int = 0
    incidents_detected: int = 0
    anomalies: list[AnomalyOut] = Field(default_factory=list)


class FeedbackCreate(BaseModel):
    """Request body for submitting feedback on an anomaly."""

    label: Literal["confirmed", "false_positive"]
    comment: str = Field(default="", max_length=500)


class FeedbackOut(BaseModel):
    """Serialized feedback record."""

    model_config = ConfigDict(from_attributes=True)

    feedback_id: int
    anomaly_id: int
    label: Literal["confirmed", "false_positive"]
    comment: str
    created_at: datetime


class BaselineSlotOut(BaseModel):
    """Serialized weekday-hour baseline slot."""

    model_config = ConfigDict(from_attributes=True)

    metric_id: int
    weekday: int
    hour: int
    median: float
    mad: float
    n_samples: int
    updated_at: datetime


class MetricHealthOut(BaseModel):
    """Metric operational health summary."""

    metric_id: int
    name: str
    total_readings: int
    latest_reading_time: datetime | None
    freshness_minutes: float | None
    open_anomalies: int
    k_multiplier: float
    min_duration_points: int
    cold_start_ready: bool


class ForecastPointOut(BaseModel):
    """Serialized forecast point."""

    model_config = ConfigDict(from_attributes=True)

    metric_id: int
    time: datetime
    yhat: float
    lower: float
    upper: float


class ThresholdLogOut(BaseModel):
    """Serialized threshold adjustment audit log entry."""

    model_config = ConfigDict(from_attributes=True)

    log_id: int
    metric_id: int
    old_k: float
    new_k: float
    reason: str
    created_at: datetime
