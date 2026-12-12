"""Firestore repository for metrics and daily-bucketed time-series readings."""

from collections import defaultdict
from datetime import datetime
from typing import Any

import pandas as pd

from app.db import (
    DbClient,
    Metric,
    make_field_filter,
    next_sequence_id,
    to_utc_datetime,
    utcnow,
)


def _encode_ts_key(ts: datetime) -> str:
    """Encode UTC datetime as a Firestore-safe map key without dots."""
    utc_ts = to_utc_datetime(ts)
    base = utc_ts.strftime("%Y-%m-%dT%H:%M:%S")
    if utc_ts.microsecond:
        return f"{base}_{utc_ts.microsecond:06d}Z"
    return f"{base}Z"


def _decode_ts_key(key: str) -> datetime:
    """Decode a Firestore reading map key back into a UTC datetime."""
    if "_" in key and key.endswith("Z"):
        head, frac_z = key.rsplit("_", 1)
        frac = frac_z[:-1]
        return to_utc_datetime(f"{head}.{frac}+00:00")
    return to_utc_datetime(key)


def _doc_to_metric(data: dict[str, Any]) -> Metric:
    """Convert Firestore document dict to Metric dataclass."""
    return Metric(
        metric_id=int(data["metric_id"]),
        name=str(data["name"]),
        unit=str(data.get("unit", "")),
        granularity_minutes=int(data.get("granularity_minutes", 60)),
        created_at=to_utc_datetime(data["created_at"]),
    )


class MetricRepository:
    """Firestore persistence operations for metrics and readings."""

    def __init__(self, db: DbClient) -> None:
        self.db = db

    def create_metric(self, name: str, unit: str = "", granularity_minutes: int = 60) -> Metric:
        """Create a new metric and initialize its default threshold document."""
        metric_id = next_sequence_id(self.db, "metrics")
        now = utcnow()
        metric = Metric(
            metric_id=metric_id,
            name=name,
            unit=unit,
            granularity_minutes=granularity_minutes,
            created_at=now,
        )
        batch = self.db.batch()
        batch.set(
            self.db.collection("metrics").document(str(metric_id)),
            {
                "metric_id": metric.metric_id,
                "name": metric.name,
                "unit": metric.unit,
                "granularity_minutes": metric.granularity_minutes,
                "created_at": metric.created_at,
            },
        )
        batch.set(
            self.db.collection("thresholds").document(str(metric_id)),
            {
                "metric_id": metric_id,
                "k_multiplier": 3.5,
                "min_duration_points": 1,
                "updated_at": now,
            },
        )
        batch.commit()
        return metric

    def get_metric(self, metric_id: int) -> Metric | None:
        """Fetch a metric by integer ID."""
        snap = self.db.collection("metrics").document(str(metric_id)).get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        return _doc_to_metric(data) if data is not None else None

    def get_metric_by_name(self, name: str) -> Metric | None:
        """Fetch a metric by unique name."""
        snaps = list(
            self.db.collection("metrics")
            .where(filter=make_field_filter("name", "==", name))
            .limit(1)
            .stream()
        )
        if not snaps:
            return None
        data = snaps[0].to_dict()
        return _doc_to_metric(data) if data is not None else None

    def list_metrics(self, limit: int = 50, offset: int = 0) -> tuple[list[Metric], int]:
        """Return paginated metrics ordered by metric_id and total count."""
        snaps = list(self.db.collection("metrics").stream())
        metrics = [_doc_to_metric(d) for s in snaps if (d := s.to_dict()) is not None]
        metrics.sort(key=lambda m: m.metric_id)
        total = len(metrics)
        return metrics[offset : offset + limit], total

    def upsert_readings(self, metric_id: int, points: list[tuple[datetime, float]]) -> int:
        """Insert or update readings idempotently using daily UTC buckets."""
        if not points:
            return 0

        dedup: dict[datetime, float] = {}
        for ts, val in points:
            utc_ts = to_utc_datetime(ts)
            dedup[utc_ts] = float(val)

        buckets: dict[str, dict[str, float]] = defaultdict(dict)
        for utc_ts, val in sorted(dedup.items(), key=lambda item: item[0]):
            date_key = utc_ts.strftime("%Y-%m-%d")
            buckets[date_key][_encode_ts_key(utc_ts)] = val

        col_ref = (
            self.db.collection("metrics").document(str(metric_id)).collection("reading_buckets")
        )
        bucket_items = sorted(buckets.items(), key=lambda item: item[0])
        chunk_size = 400
        for start in range(0, len(bucket_items), chunk_size):
            batch = self.db.batch()
            for date_key, point_map in bucket_items[start : start + chunk_size]:
                batch.set(
                    col_ref.document(date_key),
                    {"bucket_date": date_key, "points": point_map},
                    merge=True,
                )
            batch.commit()
        return len(dedup)

    def get_readings_df(
        self,
        metric_id: int,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        """Fetch readings for a metric as a UTC-sorted DataFrame(time, value)."""
        query: Any = (
            self.db.collection("metrics").document(str(metric_id)).collection("reading_buckets")
        )
        start_utc = to_utc_datetime(start_time) if start_time is not None else None
        end_utc = to_utc_datetime(end_time) if end_time is not None else None

        if start_utc is not None:
            query = query.where(
                filter=make_field_filter("bucket_date", ">=", start_utc.strftime("%Y-%m-%d"))
            )
        if end_utc is not None:
            query = query.where(
                filter=make_field_filter("bucket_date", "<=", end_utc.strftime("%Y-%m-%d"))
            )

        rows: list[tuple[datetime, float]] = []
        for snap in query.stream():
            data = snap.to_dict()
            if not data:
                continue
            point_map = data.get("points") or {}
            for ts_key, val in point_map.items():
                ts = _decode_ts_key(str(ts_key))
                if start_utc is not None and ts < start_utc:
                    continue
                if end_utc is not None and ts > end_utc:
                    continue
                rows.append((ts, float(val)))

        if not rows:
            return pd.DataFrame(columns=["time", "value"])
        rows.sort(key=lambda item: item[0])
        df = pd.DataFrame(rows, columns=["time", "value"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df["value"] = df["value"].astype(float)
        return df

    def get_reading_stats(self, metric_id: int) -> tuple[int, datetime | None, datetime | None]:
        """Return (count, earliest_time, latest_time) for a metric's readings."""
        col_ref = (
            self.db.collection("metrics").document(str(metric_id)).collection("reading_buckets")
        )
        count = 0
        earliest: datetime | None = None
        latest: datetime | None = None

        for snap in col_ref.stream():
            data = snap.to_dict()
            if not data:
                continue
            point_map = data.get("points") or {}
            count += len(point_map)
            for ts_key in point_map:
                ts = _decode_ts_key(str(ts_key))
                if earliest is None or ts < earliest:
                    earliest = ts
                if latest is None or ts > latest:
                    latest = ts

        return count, earliest, latest
