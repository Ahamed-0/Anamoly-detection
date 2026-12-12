"""Firestore repository for anomaly incidents, feedback, and forecasts."""

from datetime import timedelta
from typing import Any

from app.db import (
    Anomaly,
    DbClient,
    Feedback,
    Forecast,
    make_field_filter,
    next_sequence_id,
    to_utc_datetime,
    utcnow,
)


def _dedup_key(metric_id: int, start_time: Any, kind: str) -> str:
    """Build deterministic deduplication key for (metric_id, start_time, kind)."""
    utc_start = to_utc_datetime(start_time)
    return f"{int(metric_id)}_{utc_start.isoformat()}_{kind}"


def _doc_to_anomaly(data: dict[str, Any]) -> Anomaly:
    """Convert Firestore dict to Anomaly dataclass."""
    return Anomaly(
        anomaly_id=int(data["anomaly_id"]),
        metric_id=int(data["metric_id"]),
        start_time=to_utc_datetime(data["start_time"]),
        end_time=to_utc_datetime(data["end_time"]),
        observed=float(data["observed"]) if data.get("observed") is not None else None,
        expected=float(data["expected"]) if data.get("expected") is not None else None,
        deviation_pct=(
            float(data["deviation_pct"]) if data.get("deviation_pct") is not None else None
        ),
        score=float(data["score"]),
        severity=str(data["severity"]),
        detectors=[str(d) for d in data.get("detectors", [])],
        kind=str(data["kind"]),
        explanation=str(data["explanation"]),
        narrative=str(data["narrative"]) if data.get("narrative") is not None else None,
        status=str(data.get("status", "open")),
        created_at=to_utc_datetime(data["created_at"]),
    )


class AnomalyRepository:
    """Firestore persistence operations for anomalies, feedback, and forecasts."""

    def __init__(self, db: DbClient) -> None:
        self.db = db

    def upsert_anomalies(self, rows: list[dict[str, Any]]) -> list[Anomaly]:
        """Idempotently upsert anomalies on (metric_id, start_time, kind).

        Preserves existing anomaly_id, created_at, and user feedback status when present.
        """
        if not rows:
            return []

        metric_ids = {int(row["metric_id"]) for row in rows}
        existing_by_key: dict[str, dict[str, Any]] = {}
        for mid in metric_ids:
            snaps = (
                self.db.collection("anomalies")
                .where(filter=make_field_filter("metric_id", "==", mid))
                .stream()
            )
            for snap in snaps:
                data = snap.to_dict()
                if data is not None:
                    key = str(
                        data.get("dedup_key")
                        or _dedup_key(mid, data["start_time"], str(data["kind"]))
                    )
                    existing_by_key[key] = data

        now = utcnow()
        to_write: list[dict[str, Any]] = []
        for row in rows:
            mid = int(row["metric_id"])
            start_utc = to_utc_datetime(row["start_time"])
            end_utc = to_utc_datetime(row["end_time"])
            kind = str(row["kind"])
            key = _dedup_key(mid, start_utc, kind)

            prev = existing_by_key.get(key)
            if prev is not None:
                anomaly_id = int(prev["anomaly_id"])
                status = str(prev.get("status", "open"))
                created_at = to_utc_datetime(prev["created_at"])
                narrative = (
                    row["narrative"] if row.get("narrative") is not None else prev.get("narrative")
                )
            else:
                anomaly_id = next_sequence_id(self.db, "anomalies")
                status = str(row.get("status", "open"))
                created_at = now
                narrative = row.get("narrative")

            doc_data: dict[str, Any] = {
                "anomaly_id": anomaly_id,
                "metric_id": mid,
                "start_time": start_utc,
                "end_time": end_utc,
                "observed": float(row["observed"]) if row.get("observed") is not None else None,
                "expected": float(row["expected"]) if row.get("expected") is not None else None,
                "deviation_pct": (
                    float(row["deviation_pct"]) if row.get("deviation_pct") is not None else None
                ),
                "score": float(row["score"]),
                "severity": str(row["severity"]),
                "detectors": [str(d) for d in row["detectors"]],
                "kind": kind,
                "explanation": str(row["explanation"]),
                "narrative": narrative,
                "status": status,
                "created_at": created_at,
                "dedup_key": key,
            }
            existing_by_key[key] = doc_data
            to_write.append(doc_data)

        col_ref = self.db.collection("anomalies")
        chunk_size = 400
        for start in range(0, len(to_write), chunk_size):
            batch = self.db.batch()
            for doc_data in to_write[start : start + chunk_size]:
                batch.set(col_ref.document(str(doc_data["anomaly_id"])), doc_data)
            batch.commit()

        return [_doc_to_anomaly(d) for d in to_write]

    def get_anomaly(self, anomaly_id: int) -> Anomaly | None:
        """Fetch a single anomaly by integer ID."""
        snap = self.db.collection("anomalies").document(str(anomaly_id)).get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        return _doc_to_anomaly(data) if data is not None else None

    def list_anomalies(
        self,
        metric_id: int | None = None,
        status: str | None = None,
        severity: str | None = None,
        from_time: Any = None,
        to_time: Any = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Anomaly], int]:
        """List anomalies with optional filters and pagination."""
        snaps = self.db.collection("anomalies").stream()
        items: list[Anomaly] = []
        from_utc = to_utc_datetime(from_time) if from_time is not None else None
        to_utc = to_utc_datetime(to_time) if to_time is not None else None

        for snap in snaps:
            data = snap.to_dict()
            if data is None:
                continue
            anom = _doc_to_anomaly(data)
            if metric_id is not None and anom.metric_id != metric_id:
                continue
            if status is not None and anom.status != status:
                continue
            if severity is not None and anom.severity != severity:
                continue
            if from_utc is not None and anom.start_time < from_utc:
                continue
            if to_utc is not None and anom.start_time > to_utc:
                continue
            items.append(anom)

        items.sort(key=lambda a: (a.start_time, a.anomaly_id), reverse=True)
        total = len(items)
        return items[offset : offset + limit], total

    def count_open_anomalies(self, metric_id: int) -> int:
        """Count open anomalies for a metric."""
        snaps = (
            self.db.collection("anomalies")
            .where(filter=make_field_filter("metric_id", "==", metric_id))
            .stream()
        )
        return sum(
            1
            for snap in snaps
            if (d := snap.to_dict()) is not None and str(d.get("status")) == "open"
        )

    def add_feedback(
        self, anomaly_id: int, label: str, comment: str = ""
    ) -> tuple[Feedback, Anomaly] | None:
        """Record user feedback and update anomaly status."""
        anom_ref = self.db.collection("anomalies").document(str(anomaly_id))
        snap = anom_ref.get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        if data is None:
            return None

        feedback_id = next_sequence_id(self.db, "feedback")
        now = utcnow()
        fb = Feedback(
            feedback_id=feedback_id,
            anomaly_id=anomaly_id,
            label=label,
            comment=comment,
            created_at=now,
        )

        batch = self.db.batch()
        batch.set(
            self.db.collection("feedback").document(str(feedback_id)),
            {
                "feedback_id": fb.feedback_id,
                "anomaly_id": fb.anomaly_id,
                "label": fb.label,
                "comment": fb.comment,
                "created_at": fb.created_at,
            },
        )
        batch.update(anom_ref, {"status": label})
        batch.commit()

        data["status"] = label
        return fb, _doc_to_anomaly(data)

    def get_labelled_anomalies_since(self, metric_id: int, since: Any) -> list[Anomaly]:
        """Return confirmed or false_positive anomalies for a metric since timestamp."""
        since_utc = to_utc_datetime(since)
        snaps = (
            self.db.collection("anomalies")
            .where(filter=make_field_filter("metric_id", "==", metric_id))
            .stream()
        )
        results: list[Anomaly] = []
        for snap in snaps:
            data = snap.to_dict()
            if data is None:
                continue
            anom = _doc_to_anomaly(data)
            if anom.status in ("confirmed", "false_positive") and anom.start_time >= since_utc:
                results.append(anom)
        return results

    def get_max_abs_deviation_last_days(
        self,
        metric_id: int,
        kind: str,
        reference_time: Any,
        days: int = 30,
    ) -> float | None:
        """Return largest |deviation_pct| for given metric and kind in prior window."""
        ref_utc = to_utc_datetime(reference_time)
        since_utc = ref_utc - timedelta(days=days)
        snaps = (
            self.db.collection("anomalies")
            .where(filter=make_field_filter("metric_id", "==", metric_id))
            .stream()
        )
        max_abs: float | None = None
        for snap in snaps:
            data = snap.to_dict()
            if data is None:
                continue
            if str(data.get("kind")) != kind or data.get("deviation_pct") is None:
                continue
            start_utc = to_utc_datetime(data["start_time"])
            if since_utc <= start_utc < ref_utc:
                val = abs(float(data["deviation_pct"]))
                if max_abs is None or val > max_abs:
                    max_abs = val
        return max_abs

    def upsert_forecasts(self, metric_id: int, rows: list[dict[str, Any]]) -> int:
        """Upsert 24-hour forecast points in a single metric state document."""
        if not rows:
            return 0
        doc_ref = (
            self.db.collection("metrics")
            .document(str(metric_id))
            .collection("state")
            .document("forecasts")
        )
        points: list[dict[str, Any]] = [
            {
                "metric_id": metric_id,
                "time": to_utc_datetime(row["time"]),
                "yhat": float(row["yhat"]),
                "lower": float(row["lower"]),
                "upper": float(row["upper"]),
            }
            for row in rows
        ]
        points.sort(key=lambda p: to_utc_datetime(p["time"]))
        doc_ref.set({"metric_id": metric_id, "points": points, "updated_at": utcnow()})
        return len(points)

    def get_forecasts(self, metric_id: int) -> list[Forecast]:
        """Return stored forecast points ordered chronologically."""
        doc_ref = (
            self.db.collection("metrics")
            .document(str(metric_id))
            .collection("state")
            .document("forecasts")
        )
        snap = doc_ref.get()
        if not snap.exists:
            return []
        data = snap.to_dict() or {}
        forecasts = [
            Forecast(
                metric_id=int(raw["metric_id"]),
                time=to_utc_datetime(raw["time"]),
                yhat=float(raw["yhat"]),
                lower=float(raw["lower"]),
                upper=float(raw["upper"]),
            )
            for raw in data.get("points", [])
        ]
        forecasts.sort(key=lambda f: f.time)
        return forecasts
