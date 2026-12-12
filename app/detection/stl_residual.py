"""Detector B: STL decomposition residual with weekday-hour deseasonalization."""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from app.detection.baseline import compute_robust_mad

MAD_TO_SIGMA = 1.4826


def detect_stl_residual(
    df: pd.DataFrame,
    k: float = 3.5,
    period: int = 24,
    granularity_minutes: int = 60,
    train_residuals: np.ndarray | None = None,
) -> pd.DataFrame:
    """Decompose baseline-adjusted series via STL(period=24) and score residuals.

    Removing the weekday-hour baseline prior to STL(period=24) handles weekly
    seasonality cleanly, allowing STL to isolate residual trend and daily drift.
    """
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out = out.sort_values("time").reset_index(drop=True)

    if len(out) < max(period * 2, 14):
        out["stl_residual"] = out["value"] - out["expected"]
        out["stl_zscore_abs"] = 0.0
        out["stl_flag"] = False
        return out

    # Use baseline-removed residual so weekly effects don't leak into STL(period=24).
    base_res = (out["value"].astype(float) - out["expected"].astype(float)).to_numpy()
    series_df = pd.DataFrame({"time": out["time"], "res": base_res}).set_index("time")

    freq = f"{granularity_minutes}min"
    full_idx = pd.date_range(
        start=series_df.index.min(),
        end=series_df.index.max(),
        freq=freq,
        tz="UTC",
    )
    reindexed = series_df.reindex(full_idx)
    interpolated = reindexed["res"].interpolate(method="linear").bfill().ffill()

    if len(interpolated) < period * 2:
        stl_resid_series = reindexed["res"].fillna(0.0)
    else:
        stl_fit = STL(interpolated, period=period, robust=True).fit()
        stl_resid_series = stl_fit.resid.reindex(series_df.index)

    stl_resid = stl_resid_series.to_numpy(dtype=float)

    # Estimate scale from training residuals when available, else from series itself.
    ref_vals = (
        train_residuals
        if (train_residuals is not None and len(train_residuals) >= 24)
        else stl_resid
    )
    ref_med = float(np.median(ref_vals))
    ref_mad = compute_robust_mad(ref_vals, ref_med)
    # Apply MAD floor relative to typical expected level to avoid zero-variance collapse.
    level_floor = 0.05 * float(np.median(np.abs(out["expected"].to_numpy(dtype=float))))
    eff_mad = max(ref_mad, level_floor, 1e-6)
    robust_sigma = MAD_TO_SIGMA * eff_mad

    stl_z = (stl_resid - ref_med) / robust_sigma
    stl_z_abs = np.abs(stl_z)

    out["stl_residual"] = stl_resid
    out["stl_zscore_abs"] = stl_z_abs
    out["stl_flag"] = stl_z_abs > float(k)
    return out
