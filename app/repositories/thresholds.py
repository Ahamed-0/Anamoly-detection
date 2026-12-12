"""Firestore repository for metric thresholds, suppressed slots, and audit logs."""

from typing import Any

from app.db import (
    DbClient,
    Threshold,
    ThresholdLog,
    next_sequence_id,
    to_utc_datetime,
    utcnow,
)


def _doc_to_threshold(data: dict[str, Any]) -> Threshold:
    """Convert Firestore dict to Threshold dataclass."""
    return Threshold(
        metric_id=int(data["metric_id"]),
        k_multiplier=float(data["k_multiplier"]),
        min_duration_points=int(data["min_duration_points"]),
        updated_at=to_utc_datetime(data["updated_at"]),
    )


def _doc_to_threshold_log(data: dict[str, Any]) -> ThresholdLog:
    """Convert Firestore dict to ThresholdLog dataclass."""
    return ThresholdLog(
        log_id=int(data["log_id"]),
        metric_id=int(data["metric_id"]),
        old_k=float(data["old_k"]),
        new_k=float(data["new_k"]),
        reason=str(data["reason"]),
        created_at=to_utc_datetime(data["created_at"]),
    )


class ThresholdRepository:
    """Firestore persistence operations for sensitivity thresholds and suppressed slots."""

    def __init__(self, db: DbClient) -> None:
        self.db = db

    def get_or_create_threshold(self, metric_id: int) -> Threshold:
        """Return threshold config for a metric, creating defaults if absent."""
        doc_ref = self.db.collection("thresholds").document(str(metric_id))
        snap = doc_ref.get()
        if snap.exists:
            data = snap.to_dict()
            if data is not None:
                return _doc_to_threshold(data)

        now = utcnow()
        threshold = Threshold(
            metric_id=metric_id,
            k_multiplier=3.5,
            min_duration_points=1,
            updated_at=now,
        )
        doc_ref.set(
            {
                "metric_id": threshold.metric_id,
                "k_multiplier": threshold.k_multiplier,
                "min_duration_points": threshold.min_duration_points,
                "updated_at": threshold.updated_at,
            }
        )
        return threshold

    def update_threshold(
        self,
        metric_id: int,
        new_k: float,
        reason: str,
        min_duration_points: int | None = None,
    ) -> Threshold:
        """Update k_multiplier and record change in threshold_log."""
        threshold = self.get_or_create_threshold(metric_id)
        old_k = float(threshold.k_multiplier)
        now = utcnow()
        threshold.k_multiplier = float(new_k)
        if min_duration_points is not None:
            threshold.min_duration_points = int(min_duration_points)
        threshold.updated_at = now

        batch = self.db.batch()
        batch.set(
            self.db.collection("thresholds").document(str(metric_id)),
            {
                "metric_id": metric_id,
                "k_multiplier": threshold.k_multiplier,
                "min_duration_points": threshold.min_duration_points,
                "updated_at": threshold.updated_at,
            },
        )
        if abs(old_k - float(new_k)) > 1e-9:
            log_id = next_sequence_id(self.db, "threshold_log")
            batch.set(
                self.db.collection("metrics")
                .document(str(metric_id))
                .collection("threshold_log")
                .document(str(log_id)),
                {
                    "log_id": log_id,
                    "metric_id": metric_id,
                    "old_k": old_k,
                    "new_k": float(new_k),
                    "reason": reason,
                    "created_at": now,
                },
            )
        batch.commit()
        return threshold

    def get_suppressed_slots(self, metric_id: int) -> set[tuple[int, int]]:
        """Return set of (weekday, hour) tuples suppressed for a metric."""
        col_ref = (
            self.db.collection("metrics").document(str(metric_id)).collection("suppressed_slots")
        )
        result: set[tuple[int, int]] = set()
        for snap in col_ref.stream():
            data = snap.to_dict()
            if data is not None:
                result.add((int(data["weekday"]), int(data["hour"])))
        return result

    def add_suppressed_slot(
        self,
        metric_id: int,
        weekday: int,
        hour: int,
        reason: str,
    ) -> None:
        """Idempotently suppress a (weekday, hour) slot for a metric."""
        slot_id = f"{int(weekday)}_{int(hour)}"
        doc_ref = (
            self.db.collection("metrics")
            .document(str(metric_id))
            .collection("suppressed_slots")
            .document(slot_id)
        )
        if doc_ref.get().exists:
            return
        doc_ref.set(
            {
                "metric_id": metric_id,
                "weekday": int(weekday),
                "hour": int(hour),
                "reason": reason,
                "created_at": utcnow(),
            }
        )

    def get_threshold_logs(self, metric_id: int) -> list[ThresholdLog]:
        """Return threshold audit log entries ordered newest first."""
        col_ref = self.db.collection("metrics").document(str(metric_id)).collection("threshold_log")
        logs = [
            _doc_to_threshold_log(d)
            for snap in col_ref.stream()
            if (d := snap.to_dict()) is not None
        ]
        logs.sort(key=lambda entry: (entry.created_at, entry.log_id), reverse=True)
        return logs
