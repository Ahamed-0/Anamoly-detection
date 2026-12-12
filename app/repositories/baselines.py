"""Firestore repository for learned weekday-hour baselines."""

from typing import Any

from app.db import Baseline, DbClient, to_utc_datetime, utcnow


class BaselineRepository:
    """Firestore persistence operations for seasonal baselines."""

    def __init__(self, db: DbClient) -> None:
        self.db = db

    def upsert_baselines(self, metric_id: int, slots: list[dict[str, Any]]) -> int:
        """Upsert all (weekday, hour) baseline slots in a single metric state document."""
        if not slots:
            return 0
        now = utcnow()
        doc_ref = (
            self.db.collection("metrics")
            .document(str(metric_id))
            .collection("state")
            .document("baselines")
        )
        existing_snap = doc_ref.get()
        slot_map: dict[str, dict[str, Any]] = {}
        if existing_snap.exists:
            existing_data = existing_snap.to_dict() or {}
            for raw in existing_data.get("slots", []):
                key = f"{int(raw['weekday'])}_{int(raw['hour'])}"
                slot_map[key] = dict(raw)

        for slot in slots:
            wd = int(slot["weekday"])
            hr = int(slot["hour"])
            slot_map[f"{wd}_{hr}"] = {
                "metric_id": metric_id,
                "weekday": wd,
                "hour": hr,
                "median": float(slot["median"]),
                "mad": float(slot["mad"]),
                "n_samples": int(slot["n_samples"]),
                "updated_at": now,
            }

        ordered_slots = sorted(slot_map.values(), key=lambda s: (int(s["weekday"]), int(s["hour"])))
        doc_ref.set({"metric_id": metric_id, "slots": ordered_slots, "updated_at": now})
        return len(slots)

    def get_baselines(self, metric_id: int) -> list[Baseline]:
        """Fetch all baseline slots for a metric ordered by (weekday, hour)."""
        doc_ref = (
            self.db.collection("metrics")
            .document(str(metric_id))
            .collection("state")
            .document("baselines")
        )
        snap = doc_ref.get()
        if not snap.exists:
            return []
        data = snap.to_dict() or {}
        baselines = [
            Baseline(
                metric_id=int(raw["metric_id"]),
                weekday=int(raw["weekday"]),
                hour=int(raw["hour"]),
                median=float(raw["median"]),
                mad=float(raw["mad"]),
                n_samples=int(raw["n_samples"]),
                updated_at=to_utc_datetime(raw["updated_at"]),
            )
            for raw in data.get("slots", [])
        ]
        baselines.sort(key=lambda b: (b.weekday, b.hour))
        return baselines
