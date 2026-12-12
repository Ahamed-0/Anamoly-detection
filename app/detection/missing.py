"""Missing data detector for gaps of >=2 consecutive expected timestamps."""

from datetime import timedelta

import pandas as pd

from app.detection.baseline import BaselineModel
from app.detection.incidents import DetectedIncident, compute_severity


def detect_missing_gaps(
    readings_df: pd.DataFrame,
    granularity_minutes: int = 60,
    min_missing_points: int = 2,
    k: float = 3.5,
    baseline_model: BaselineModel | None = None,
    previous_time: pd.Timestamp | None = None,
) -> list[DetectedIncident]:
    """Detect gaps of >=2 consecutive expected timestamps and emit 'missing' incidents."""
    if readings_df.empty:
        return []

    df = readings_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    step = timedelta(minutes=granularity_minutes)
    times = [pd.Timestamp(t) for t in df["time"].tolist()]
    if previous_time is not None:
        prev_utc = (
            previous_time.tz_localize("UTC")
            if previous_time.tzinfo is None
            else previous_time.tz_convert("UTC")
        )
        if prev_utc < times[0]:
            times = [prev_utc, *times]

    slot_medians: dict[tuple[int, int], float] = {}
    if baseline_model is not None and not baseline_model.is_cold_start:
        for _, row in baseline_model.slot_table.iterrows():
            slot_medians[(int(row["weekday"]), int(row["hour"]))] = float(row["median"])

    incidents: list[DetectedIncident] = []
    for i in range(1, len(times)):
        delta = times[i] - times[i - 1]
        n_steps = int(round(delta.total_seconds() / step.total_seconds()))
        n_missing = n_steps - 1
        if n_missing >= min_missing_points:
            gap_start = (times[i - 1] + step).to_pydatetime()
            gap_end = (times[i] - step).to_pydatetime()
            slot = (gap_start.weekday(), gap_start.hour)
            expected_val = slot_medians.get(slot)
            score = float(n_missing)
            severity = compute_severity(score=score, duration_points=n_missing, k=k)
            incidents.append(
                DetectedIncident(
                    start_time=gap_start,
                    end_time=gap_end,
                    observed=None,
                    expected=round(expected_val, 4) if expected_val is not None else None,
                    deviation_pct=-100.0,
                    score=round(score, 4),
                    severity=severity,
                    detectors=["missing"],
                    kind="missing",
                    duration_points=n_missing,
                )
            )
    return incidents
