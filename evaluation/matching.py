"""Event-level evaluation matching with 1-point tolerance and 1-to-1 assignment."""

from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd


@dataclass(frozen=True)
class EventWindow:
    """Normalized anomaly window for evaluation matching."""

    start_time: datetime
    end_time: datetime
    kind: str = "any"


@dataclass(frozen=True)
class EvaluationMetrics:
    """Event-level detection evaluation summary."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    mean_detection_delay_hours: float | None
    alerts_per_day: float
    fp_rate: float


def _to_utc_datetime(val: object) -> datetime:
    """Convert timestamp-like value to timezone-aware UTC datetime."""
    ts = pd.Timestamp(val)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    dt = ts.to_pydatetime()
    assert isinstance(dt, datetime)
    return dt


def evaluate_events(
    predicted: list[EventWindow],
    ground_truth: list[EventWindow],
    eval_days: float,
    granularity_minutes: int = 60,
    tolerance_points: int = 1,
) -> EvaluationMetrics:
    """Match predicted incidents to ground-truth events with 1-to-1 greedy overlap.

    A predicted window [p_start, p_end] matches a ground-truth window [g_start, g_end]
    if they overlap when the ground-truth window is expanded by ``tolerance_points``
    steps on each side. Each ground-truth event can match at most once.
    """
    tol = timedelta(minutes=granularity_minutes * tolerance_points)
    pred_sorted = sorted(predicted, key=lambda e: (_to_utc_datetime(e.start_time), e.end_time))
    gt_sorted = sorted(ground_truth, key=lambda e: (_to_utc_datetime(e.start_time), e.end_time))

    matched_gt: set[int] = set()
    delays_hours: list[float] = []
    tp = 0

    for pred in pred_sorted:
        p_start = _to_utc_datetime(pred.start_time)
        p_end = _to_utc_datetime(pred.end_time)
        matched_idx: int | None = None

        for gt_idx, gt in enumerate(gt_sorted):
            if gt_idx in matched_gt:
                continue
            g_start = _to_utc_datetime(gt.start_time)
            g_end = _to_utc_datetime(gt.end_time)
            if p_start <= (g_end + tol) and p_end >= (g_start - tol):
                matched_idx = gt_idx
                break

        if matched_idx is not None:
            matched_gt.add(matched_idx)
            tp += 1
            gt_start = _to_utc_datetime(gt_sorted[matched_idx].start_time)
            delay_hrs = max(0.0, (p_start - gt_start).total_seconds() / 3600.0)
            delays_hours.append(delay_hrs)

    fp = len(pred_sorted) - tp
    fn = len(gt_sorted) - tp

    precision = tp / len(pred_sorted) if pred_sorted else (1.0 if not gt_sorted else 0.0)
    recall = tp / len(gt_sorted) if gt_sorted else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_delay = sum(delays_hours) / len(delays_hours) if delays_hours else None
    safe_days = max(eval_days, 1e-6)
    alerts_per_day = len(pred_sorted) / safe_days
    fp_rate = fp / len(pred_sorted) if pred_sorted else 0.0

    return EvaluationMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        mean_detection_delay_hours=round(mean_delay, 3) if mean_delay is not None else None,
        alerts_per_day=round(alerts_per_day, 4),
        fp_rate=round(fp_rate, 4),
    )


def ground_truth_df_to_windows(gt_df: pd.DataFrame) -> list[EventWindow]:
    """Convert simulator ground-truth DataFrame into EventWindow objects."""
    if gt_df.empty:
        return []
    return [
        EventWindow(
            start_time=_to_utc_datetime(row["start_time"]),
            end_time=_to_utc_datetime(row["end_time"]),
            kind=str(row["kind"]),
        )
        for _, row in gt_df.iterrows()
    ]
