"""Merge consecutive flagged points into anomaly incidents with severity scoring."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import pandas as pd

SeverityLevel = Literal["low", "medium", "high"]
IncidentKind = Literal["spike", "drop", "level_shift", "missing"]


@dataclass(frozen=True)
class DetectedIncident:
    """Normalized anomaly incident ready for explanation and persistence."""

    start_time: datetime
    end_time: datetime
    observed: float | None
    expected: float | None
    deviation_pct: float | None
    score: float
    severity: SeverityLevel
    detectors: list[str]
    kind: IncidentKind
    duration_points: int


def compute_severity(score: float, duration_points: int, k: float) -> SeverityLevel:
    """Compute incident severity from peak z-equivalent score and duration."""
    if score > 2.0 * k or duration_points >= 4:
        return "high"
    if score > 1.5 * k or duration_points >= 2:
        return "medium"
    return "low"


def _resolve_incident_kind(group: pd.DataFrame) -> IncidentKind:
    """Determine dominant kind for a merged group of flagged points."""
    if "kind" in group.columns:
        kinds = [str(v) for v in group["kind"].tolist() if pd.notna(v)]
        if "level_shift" in kinds and kinds.count("level_shift") >= max(1, len(kinds) // 2):
            return "level_shift"
        if "drop" in kinds and kinds.count("drop") > kinds.count("spike"):
            return "drop"
        if "spike" in kinds:
            return "spike"
    avg_res = float(group["residual"].mean()) if "residual" in group.columns else 0.0
    return "spike" if avg_res >= 0.0 else "drop"


def merge_incidents(
    scored_df: pd.DataFrame,
    k: float = 3.5,
    min_duration_points: int = 1,
    granularity_minutes: int = 60,
    gap_tolerance_steps: int = 1,
) -> list[DetectedIncident]:
    """Merge consecutive flagged points into incidents with 1-step gap tolerance.

    Drops incidents shorter than ``min_duration_points``.
    """
    if scored_df.empty or "is_flagged" not in scored_df.columns:
        return []

    flagged = scored_df[scored_df["is_flagged"].astype(bool)].copy()
    if flagged.empty:
        return []

    flagged["time"] = pd.to_datetime(flagged["time"], utc=True)
    flagged = flagged.sort_values("time").reset_index(drop=True)

    max_gap = timedelta(minutes=granularity_minutes * (gap_tolerance_steps + 1))

    # Group contiguous flagged rows within gap tolerance and consistent direction.
    groups: list[list[int]] = []
    current_group: list[int] = [0]

    for idx in range(1, len(flagged)):
        prev_idx = current_group[-1]
        prev_time = flagged.loc[prev_idx, "time"]
        curr_time = flagged.loc[idx, "time"]
        prev_sign = float(flagged.loc[prev_idx, "residual"]) >= 0.0
        curr_sign = float(flagged.loc[idx, "residual"]) >= 0.0

        if (curr_time - prev_time) <= max_gap and prev_sign == curr_sign:
            current_group.append(idx)
        else:
            groups.append(current_group)
            current_group = [idx]
    groups.append(current_group)

    incidents: list[DetectedIncident] = []
    for row_indices in groups:
        grp = flagged.iloc[row_indices]
        duration_points = len(grp)
        if duration_points < min_duration_points:
            continue

        score_col = "ensemble_score" if "ensemble_score" in grp.columns else "zscore_abs"
        peak_pos = int(grp[score_col].astype(float).idxmax())
        peak_row = flagged.loc[peak_pos]

        observed = float(peak_row["value"])
        expected = float(peak_row["expected"])
        deviation_pct = (
            ((observed - expected) / abs(expected)) * 100.0 if abs(expected) > 1e-9 else 0.0
        )
        peak_score = float(grp[score_col].astype(float).max())

        detector_set: set[str] = set()
        if "detectors_triggered" in grp.columns:
            for item in grp["detectors_triggered"]:
                if isinstance(item, list | tuple | set):
                    detector_set.update(str(d) for d in item)
        if not detector_set:
            detector_set.add("z-score")

        kind = _resolve_incident_kind(grp)
        severity = compute_severity(peak_score, duration_points, k)

        incidents.append(
            DetectedIncident(
                start_time=pd.Timestamp(grp["time"].min()).to_pydatetime(),
                end_time=pd.Timestamp(grp["time"].max()).to_pydatetime(),
                observed=round(observed, 4),
                expected=round(expected, 4),
                deviation_pct=round(deviation_pct, 2),
                score=round(peak_score, 4),
                severity=severity,
                detectors=sorted(detector_set),
                kind=kind,
                duration_points=duration_points,
            )
        )

    return incidents
