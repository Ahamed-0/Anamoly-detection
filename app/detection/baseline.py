"""Seasonal weekday-hour baseline estimation using median and MAD."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_SLOT_SAMPLES = 4
MAD_MIN_FLOOR = 1e-6
MAD_REL_FLOOR = 0.05


@dataclass(frozen=True)
class BaselineModel:
    """Learned seasonal baseline model ready for scoring."""

    is_cold_start: bool
    history_days: float
    slot_table: pd.DataFrame
    hour_table: pd.DataFrame
    global_median: float
    global_mad: float
    message: str


def compute_robust_mad(values: np.ndarray, median_val: float) -> float:
    """Compute floored MAD = max(mad, 0.05 * |median|, 1e-6)."""
    if len(values) == 0:
        return MAD_MIN_FLOOR
    raw_mad = float(np.median(np.abs(values - median_val)))
    floor = max(MAD_REL_FLOOR * abs(median_val), MAD_MIN_FLOOR)
    return max(raw_mad, floor)


def fit_baseline(
    train_df: pd.DataFrame,
    cold_start_min_days: int = 14,
) -> BaselineModel:
    """Fit per-(weekday, hour) median and floored MAD strictly from training data.

    Returns a cold-start BaselineModel if training history is shorter than
    ``cold_start_min_days`` days.
    """
    empty_slots = pd.DataFrame(columns=["weekday", "hour", "median", "mad", "n_samples"])
    empty_hours = pd.DataFrame(columns=["hour", "median", "mad", "n_samples"])

    if train_df.empty:
        return BaselineModel(
            is_cold_start=True,
            history_days=0.0,
            slot_table=empty_slots,
            hour_table=empty_hours,
            global_median=0.0,
            global_mad=MAD_MIN_FLOOR,
            message="Cold start: no training readings available.",
        )

    df = train_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time")

    span_days = float((df["time"].max() - df["time"].min()).total_seconds() / 86400.0)
    if span_days < float(cold_start_min_days):
        return BaselineModel(
            is_cold_start=True,
            history_days=round(span_days, 2),
            slot_table=empty_slots,
            hour_table=empty_hours,
            global_median=float(df["value"].median()),
            global_mad=compute_robust_mad(
                df["value"].to_numpy(dtype=float), float(df["value"].median())
            ),
            message=(
                f"Cold start: need at least {cold_start_min_days} days of training "
                f"history (found {span_days:.2f} days)."
            ),
        )

    df["weekday"] = df["time"].dt.day_of_week.astype(int)
    df["hour"] = df["time"].dt.hour.astype(int)

    global_med = float(df["value"].median())
    global_mad = compute_robust_mad(df["value"].to_numpy(dtype=float), global_med)

    # Hour-of-day fallback table.
    hour_rows: list[dict[str, float | int]] = []
    for hour_val, grp in df.groupby("hour"):
        vals = grp["value"].to_numpy(dtype=float)
        med = float(np.median(vals))
        hour_rows.append(
            {
                "hour": int(hour_val),
                "median": med,
                "mad": compute_robust_mad(vals, med),
                "n_samples": len(vals),
            }
        )
    hour_table = pd.DataFrame(hour_rows)
    hour_lookup = {
        int(r["hour"]): (float(r["median"]), float(r["mad"]), int(r["n_samples"]))
        for _, r in hour_table.iterrows()
    }

    # Full (weekday, hour) table with fallback to hour-of-day when n_samples < 4.
    slot_rows: list[dict[str, float | int]] = []
    grouped = {
        (int(wd), int(hr)): grp["value"].to_numpy(dtype=float)
        for (wd, hr), grp in df.groupby(["weekday", "hour"])
    }
    for wd in range(7):
        for hr in range(24):
            vals = grouped.get((wd, hr))
            if vals is not None and len(vals) >= MIN_SLOT_SAMPLES:
                med = float(np.median(vals))
                mad = compute_robust_mad(vals, med)
                n_samples = len(vals)
            elif hr in hour_lookup:
                med, mad, n_samples = hour_lookup[hr]
            else:
                med, mad, n_samples = global_med, global_mad, 0
            slot_rows.append(
                {
                    "weekday": wd,
                    "hour": hr,
                    "median": med,
                    "mad": mad,
                    "n_samples": n_samples,
                }
            )

    slot_table = pd.DataFrame(slot_rows)
    return BaselineModel(
        is_cold_start=False,
        history_days=round(span_days, 2),
        slot_table=slot_table,
        hour_table=hour_table,
        global_median=global_med,
        global_mad=global_mad,
        message=f"Baseline fitted on {span_days:.2f} days ({len(df)} readings).",
    )


def attach_baseline(score_df: pd.DataFrame, model: BaselineModel) -> pd.DataFrame:
    """Attach expected median, mad, weekday, and hour to each row of score_df."""
    if model.is_cold_start:
        raise ValueError(model.message)

    out = score_df.copy()
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out = out.sort_values("time").reset_index(drop=True)
    out["weekday"] = out["time"].dt.day_of_week.astype(int)
    out["hour"] = out["time"].dt.hour.astype(int)

    merged = out.merge(
        model.slot_table[["weekday", "hour", "median", "mad", "n_samples"]],
        on=["weekday", "hour"],
        how="left",
    )
    merged["expected"] = merged["median"].fillna(model.global_median).astype(float)
    merged["mad"] = merged["mad"].fillna(model.global_mad).astype(float)
    merged["n_samples"] = merged["n_samples"].fillna(0).astype(int)
    return merged.drop(columns=["median"])
