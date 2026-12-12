"""Holt-Winters 24-hour seasonal forecast with confidence bounds."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass(frozen=True)
class ForecastPoint:
    """Single predicted future timestamp with confidence band."""

    time: datetime
    yhat: float
    lower: float
    upper: float


def fit_holtwinters_forecast(
    readings_df: pd.DataFrame,
    horizon_steps: int = 24,
    seasonal_periods: int = 24,
    granularity_minutes: int = 60,
    z_interval: float = 1.96,
) -> list[ForecastPoint]:
    """Fit additive Holt-Winters ExponentialSmoothing and forecast next 24 hours.

    Requires at least ``2 * seasonal_periods`` points on a regular grid.
    """
    if readings_df.empty:
        raise ValueError("Cannot generate forecast from empty readings.")

    df = readings_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates(subset=["time"]).set_index("time")

    freq = f"{granularity_minutes}min"
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq=freq, tz="UTC")
    series = (
        df["value"].astype(float).reindex(full_idx).interpolate(method="linear").bfill().ffill()
    )

    if len(series) < seasonal_periods * 2:
        raise ValueError(
            f"Need at least {seasonal_periods * 2} regular observations for Holt-Winters "
            f"(found {len(series)})."
        )

    # Cap fitting history to last 30 days (720 hours) for fast, responsive estimation.
    if len(series) > 720:
        series = series.iloc[-720:]

    model = ExponentialSmoothing(
        series,
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True)
    preds = fitted.forecast(steps=horizon_steps)

    residuals = (series - fitted.fittedvalues).dropna().to_numpy(dtype=float)
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 2 else 1.0
    sigma = max(sigma, 1e-6)

    non_negative = bool((series >= 0.0).all())
    future_times = pd.date_range(
        start=series.index.max() + pd.Timedelta(minutes=granularity_minutes),
        periods=horizon_steps,
        freq=freq,
        tz="UTC",
    )

    points: list[ForecastPoint] = []
    for step_idx, (ts, yhat_raw) in enumerate(
        zip(future_times, preds.to_numpy(), strict=True), start=1
    ):
        yhat = float(yhat_raw)
        # Slightly widen prediction band with forecast horizon.
        half_width = (
            z_interval * sigma * float(np.sqrt(1.0 + (step_idx - 1) / float(horizon_steps)))
        )
        lower = yhat - half_width
        upper = yhat + half_width
        if non_negative:
            yhat = max(0.0, yhat)
            lower = max(0.0, lower)
            upper = max(lower, upper)
        points.append(
            ForecastPoint(
                time=pd.Timestamp(ts).to_pydatetime(),
                yhat=round(yhat, 4),
                lower=round(lower, 4),
                upper=round(upper, 4),
            )
        )
    return points
