"""Tests for Cloud Firestore repository bucketing and configuration handling."""

from datetime import UTC, datetime

import pytest

from app.config import Settings
from app.db import InMemoryFirestoreClient, build_firestore_client
from app.repositories.anomalies import AnomalyRepository
from app.repositories.readings import MetricRepository


def test_readings_daily_bucketing_merge_and_date_filter() -> None:
    """Readings pack into daily UTC buckets, merge updates, and filter by date bounds."""
    db = InMemoryFirestoreClient()
    repo = MetricRepository(db)
    metric = repo.create_metric("api_latency", "ms")

    t1 = datetime(2026, 4, 1, 23, 0, tzinfo=UTC)
    t2 = datetime(2026, 4, 2, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 4, 2, 1, 0, tzinfo=UTC)
    assert repo.upsert_readings(metric.metric_id, [(t1, 10.0), (t2, 20.0)]) == 2

    # Merge a new point onto 2026-04-02 and overwrite t2 without dropping t1/t3.
    assert repo.upsert_readings(metric.metric_id, [(t2, 25.0), (t3, 30.0)]) == 2

    count, earliest, latest = repo.get_reading_stats(metric.metric_id)
    assert count == 3
    assert earliest == t1
    assert latest == t3

    df_all = repo.get_readings_df(metric.metric_id)
    assert list(df_all["value"]) == [10.0, 25.0, 30.0]

    df_filtered = repo.get_readings_df(metric.metric_id, start_time=t2, end_time=t2)
    assert list(df_filtered["value"]) == [25.0]


def test_upsert_anomalies_preserves_feedback_status() -> None:
    """Re-upserting an anomaly on (metric_id, start_time, kind) preserves user status."""
    db = InMemoryFirestoreClient()
    metric = MetricRepository(db).create_metric("orders", "orders/hr")
    anom_repo = AnomalyRepository(db)

    t0 = datetime(2026, 4, 5, 14, 0, tzinfo=UTC)
    first = anom_repo.upsert_anomalies(
        [
            {
                "metric_id": metric.metric_id,
                "start_time": t0,
                "end_time": t0,
                "observed": 500.0,
                "expected": 200.0,
                "deviation_pct": 150.0,
                "score": 5.0,
                "severity": "high",
                "detectors": ["z-score", "stl-residual"],
                "kind": "spike",
                "explanation": "Initial explanation",
            }
        ]
    )
    assert len(first) == 1
    anom_id = first[0].anomaly_id

    anom_repo.add_feedback(anom_id, "confirmed", "Real promo event")

    second = anom_repo.upsert_anomalies(
        [
            {
                "metric_id": metric.metric_id,
                "start_time": t0,
                "end_time": t0,
                "observed": 510.0,
                "expected": 200.0,
                "deviation_pct": 155.0,
                "score": 5.2,
                "severity": "high",
                "detectors": ["z-score", "stl-residual"],
                "kind": "spike",
                "explanation": "Updated explanation",
            }
        ]
    )
    assert second[0].anomaly_id == anom_id
    assert second[0].status == "confirmed"
    assert second[0].explanation == "Updated explanation"


def test_build_firestore_client_requires_config_when_not_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Firestore initialization raises a clear error if no credentials/emulator exist."""
    monkeypatch.delenv("FIRESTORE_EMULATOR_HOST", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    with pytest.raises(RuntimeError, match="Firebase Firestore is not configured"):
        build_firestore_client(
            Settings(
                firebase_use_in_memory=False,
                firebase_credentials_path="",
                firebase_project_id="",
            )
        )
