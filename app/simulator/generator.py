"""Seeded synthetic time-series generator with multiple profiles and labelled anomalies."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ProfileName = Literal["web_traffic", "orders", "sensor_temperature"]
AnomalyKind = Literal["spike", "drop", "level_shift", "missing"]


@dataclass(frozen=True)
class MetricProfile:
    """Configuration for a synthetic metric's baseline and noise characteristics."""

    name: ProfileName
    unit: str
    base_level: float
    daily_amplitude: float
    weekly_amplitude: float
    trend_per_day: float
    noise_std: float
    non_negative: bool


PROFILES: dict[ProfileName, MetricProfile] = {
    "web_traffic": MetricProfile(
        name="web_traffic",
        unit="req/min",
        base_level=1000.0,
        daily_amplitude=350.0,
        weekly_amplitude=160.0,
        trend_per_day=1.0,
        noise_std=32.0,
        non_negative=True,
    ),
    "orders": MetricProfile(
        name="orders",
        unit="orders/hr",
        base_level=240.0,
        daily_amplitude=95.0,
        weekly_amplitude=45.0,
        trend_per_day=0.35,
        noise_std=11.0,
        non_negative=True,
    ),
    "sensor_temperature": MetricProfile(
        name="sensor_temperature",
        unit="degC",
        base_level=24.0,
        daily_amplitude=3.5,
        weekly_amplitude=0.7,
        trend_per_day=0.01,
        noise_std=0.38,
        non_negative=False,
    ),
}


@dataclass(frozen=True)
class SimulationResult:
    """Output of synthetic time-series generation."""

    profile: MetricProfile
    readings_df: pd.DataFrame
    ground_truth_df: pd.DataFrame


def generate_synthetic_series(
    profile_name: ProfileName = "web_traffic",
    days: int = 90,
    seed: int = 42,
    n_anomalies: int = 16,
    start_time: datetime | None = None,
    metric_name: str | None = None,
    ground_truth_dir: Path | None = None,
) -> SimulationResult:
    """Generate an hourly synthetic series with daily/weekly seasonality and labelled anomalies.

    Anomalies are injected after an initial 18-day warm-up period so that cold-start
    and baseline estimation windows remain largely uncontaminated.
    """
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_name}'.")
    if days < 1:
        raise ValueError("days must be >= 1.")
    if n_anomalies < 0:
        raise ValueError("n_anomalies must be >= 0.")

    profile = PROFILES[profile_name]
    rng = np.random.default_rng(seed)

    base_start = start_time or datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    if base_start.tzinfo is None:
        base_start = base_start.replace(tzinfo=UTC)

    n_hours = days * 24
    timestamps = pd.date_range(start=base_start, periods=n_hours, freq="1h", tz="UTC")
    hours = timestamps.hour.to_numpy(dtype=float)
    weekdays = timestamps.day_of_week.to_numpy(dtype=float)
    elapsed_days = np.arange(n_hours, dtype=float) / 24.0

    # Daily cycle peaks mid-afternoon (14:00), troughs early morning (02:00-04:00).
    daily = profile.daily_amplitude * np.sin(2.0 * np.pi * (hours - 8.0) / 24.0)

    # Weekly cycle: lower weekend traffic/orders, gentle weekly drift for sensor.
    if profile.name in ("web_traffic", "orders"):
        weekend_mask = np.where(weekdays >= 5, -1.0, 0.35)
        weekly = profile.weekly_amplitude * weekend_mask
    else:
        weekly = profile.weekly_amplitude * np.sin(2.0 * np.pi * weekdays / 7.0)

    trend = profile.trend_per_day * elapsed_days
    noise = rng.normal(0.0, profile.noise_std, size=n_hours)

    values = profile.base_level + daily + weekly + trend + noise
    if profile.non_negative:
        values = np.maximum(values, 1.0)

    # Inject non-overlapping anomalies after warm-up period.
    warmup_hours = min(18 * 24, max(24, n_hours // 3))
    latest_start = n_hours - 14
    ground_truth_rows: list[dict[str, object]] = []
    missing_indices: set[int] = set()

    if n_anomalies > 0 and latest_start > warmup_hours:
        kinds_cycle: list[AnomalyKind] = ["spike", "drop", "level_shift", "missing"]
        occupied = np.zeros(n_hours, dtype=bool)
        occupied[:warmup_hours] = True
        occupied[-8:] = True

        # Divide evaluation range into evenly spaced slots with jitter to avoid overlaps.
        usable = latest_start - warmup_hours
        stride = max(16, usable // max(n_anomalies, 1))
        chosen = 0
        attempt = 0

        while chosen < n_anomalies and attempt < n_anomalies * 12:
            kind = kinds_cycle[chosen % len(kinds_cycle)]
            slot_start = warmup_hours + (chosen * stride) % max(1, usable - 12)
            jitter = int(rng.integers(0, max(1, min(8, stride // 2))))
            idx = min(latest_start - 1, slot_start + jitter)

            if kind in ("spike", "drop"):
                duration = int(rng.integers(1, 4))  # 1 to 3 hours
            elif kind == "level_shift":
                duration = int(rng.integers(6, 11))  # 6 to 10 hours
            else:
                duration = int(rng.integers(2, 5))  # 2 to 4 missing hours

            end_idx = min(n_hours - 2, idx + duration - 1)
            # Require at least a 4-hour buffer around existing events.
            buf_start = max(0, idx - 4)
            buf_end = min(n_hours, end_idx + 5)
            if occupied[buf_start:buf_end].any():
                attempt += 1
                idx = int(rng.integers(warmup_hours, max(warmup_hours + 1, latest_start - 10)))
                end_idx = min(n_hours - 2, idx + duration - 1)
                buf_start = max(0, idx - 4)
                buf_end = min(n_hours, end_idx + 5)
                if occupied[buf_start:buf_end].any():
                    continue

            occupied[buf_start:buf_end] = True
            actual_duration = end_idx - idx + 1
            magnitude = 0.0

            if kind == "spike":
                scale = float(rng.uniform(5.5, 9.0)) * profile.noise_std
                if profile.non_negative:
                    scale = max(scale, 0.45 * float(np.median(values[idx : end_idx + 1])))
                values[idx : end_idx + 1] += scale
                magnitude = round(scale, 3)
            elif kind == "drop":
                scale = float(rng.uniform(5.5, 8.5)) * profile.noise_std
                if profile.non_negative:
                    drop_pct = float(rng.uniform(0.48, 0.72))
                    delta = values[idx : end_idx + 1] * drop_pct
                    values[idx : end_idx + 1] = np.maximum(0.5, values[idx : end_idx + 1] - delta)
                    magnitude = round(float(np.mean(delta)), 3)
                else:
                    values[idx : end_idx + 1] -= scale
                    magnitude = round(scale, 3)
            elif kind == "level_shift":
                sign = 1.0 if rng.random() >= 0.5 else -1.0
                shift = sign * float(rng.uniform(4.5, 6.5)) * profile.noise_std
                values[idx : end_idx + 1] += shift
                if profile.non_negative:
                    values[idx : end_idx + 1] = np.maximum(0.5, values[idx : end_idx + 1])
                magnitude = round(shift, 3)
            elif kind == "missing":
                for m_idx in range(idx, end_idx + 1):
                    missing_indices.add(m_idx)
                magnitude = float(actual_duration)

            chosen += 1
            ground_truth_rows.append(
                {
                    "event_id": chosen,
                    "profile": profile.name,
                    "metric_name": metric_name or profile.name,
                    "kind": kind,
                    "start_time": timestamps[idx].isoformat(),
                    "end_time": timestamps[end_idx].isoformat(),
                    "duration_points": actual_duration,
                    "magnitude": magnitude,
                }
            )

    keep_mask = np.array([i not in missing_indices for i in range(n_hours)], dtype=bool)
    readings_df = pd.DataFrame(
        {
            "time": timestamps[keep_mask],
            "value": np.round(values[keep_mask], 4),
        }
    ).reset_index(drop=True)

    gt_cols = [
        "event_id",
        "profile",
        "metric_name",
        "kind",
        "start_time",
        "end_time",
        "duration_points",
        "magnitude",
    ]
    ground_truth_df = pd.DataFrame(ground_truth_rows, columns=gt_cols)
    if not ground_truth_df.empty:
        ground_truth_df = ground_truth_df.sort_values("start_time").reset_index(drop=True)

    if ground_truth_dir is not None:
        ground_truth_dir.mkdir(parents=True, exist_ok=True)
        out_path = ground_truth_dir / f"ground_truth_{seed}.csv"
        ground_truth_df.to_csv(out_path, index=False)

    return SimulationResult(
        profile=profile,
        readings_df=readings_df,
        ground_truth_df=ground_truth_df,
    )


def load_readings_from_csv_bytes(raw_bytes: bytes) -> list[tuple[datetime, float]]:
    """Parse CSV bytes with columns (time, value) into validated (datetime, float) tuples."""
    if not raw_bytes.strip():
        raise ValueError("CSV payload is empty.")
    import io

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc

    required = {"time", "value"}
    if not required.issubset({str(c).strip().lower() for c in df.columns}):
        raise ValueError("CSV must contain 'time' and 'value' columns.")

    df.columns = [str(c).strip().lower() for c in df.columns]
    if df.empty:
        raise ValueError("CSV contains no reading rows.")

    try:
        parsed_times = pd.to_datetime(df["time"], utc=True, errors="raise")
    except Exception as exc:
        raise ValueError(f"Invalid timestamp in CSV 'time' column: {exc}") from exc

    try:
        parsed_values = pd.to_numeric(df["value"], errors="raise").astype(float)
    except Exception as exc:
        raise ValueError(f"Invalid numeric value in CSV 'value' column: {exc}") from exc

    if bool(parsed_values.isna().any()) or bool(np.isinf(parsed_values.to_numpy()).any()):
        raise ValueError("CSV contains NaN or infinite values.")

    return [
        (ts.to_pydatetime(), float(val))
        for ts, val in zip(parsed_times, parsed_values, strict=True)
    ]


def to_reading_tuples(df: pd.DataFrame) -> list[tuple[datetime, float]]:
    """Convert DataFrame(time, value) to list of (UTC datetime, float)."""
    return [
        (
            pd.Timestamp(ts).tz_convert("UTC").to_pydatetime()
            if pd.Timestamp(ts).tzinfo is not None
            else pd.Timestamp(ts).tz_localize("UTC").to_pydatetime(),
            float(val),
        )
        for ts, val in zip(df["time"], df["value"], strict=True)
    ]


def ensure_utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(UTC)


def default_start_for_days(days: int) -> datetime:
    """Return a clean UTC hourly start timestamp ending near the current hour."""
    now_hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    return now_hour - timedelta(days=days)
