"""Prometheus instrumentation counters, histograms, and gauges."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

INGEST_POINTS_TOTAL = Counter(
    "anomaly_platform_ingest_points_total",
    "Total number of time-series reading points ingested.",
    ["metric_name"],
)

DETECTION_RUNS_TOTAL = Counter(
    "anomaly_platform_detection_runs_total",
    "Total detection pipeline runs executed.",
    ["metric_name", "status"],
)

DETECTION_DURATION_SECONDS = Histogram(
    "anomaly_platform_detection_duration_seconds",
    "Duration of detection pipeline executions in seconds.",
    ["metric_name"],
)

ANOMALIES_DETECTED_TOTAL = Counter(
    "anomaly_platform_anomalies_detected_total",
    "Total anomaly incidents persisted across runs.",
    ["metric_name", "kind", "severity"],
)

FEEDBACK_SUBMITTED_TOTAL = Counter(
    "anomaly_platform_feedback_total",
    "Total user feedback submissions.",
    ["label"],
)

OPEN_ANOMALIES_GAUGE = Gauge(
    "anomaly_platform_open_anomalies",
    "Current count of open anomalies per metric.",
    ["metric_name"],
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Return latest Prometheus text exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
