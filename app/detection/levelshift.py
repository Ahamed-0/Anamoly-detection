"""Detector D: Sustained level-shift detection on rolling residual mean."""

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826


def detect_levelshift(
    df: pd.DataFrame,
    window: int = 6,
    sigma_multiplier: float = 2.0,
    min_consecutive: int = 6,
) -> pd.DataFrame:
    """Flag sustained level shifts where 6-point rolling mean exceeds +-2*robust_sigma
    for at least 6 consecutive points.
    """
    out = df.copy()
    if out.empty:
        out["levelshift_score"] = pd.Series(dtype=float)
        out["levelshift_flag"] = pd.Series(dtype=bool)
        return out

    residual = (out["value"].astype(float) - out["expected"].astype(float)).astype(float)
    robust_sigma = MAD_TO_SIGMA * np.maximum(out["mad"].astype(float), 1e-6)
    rolling_mean = residual.rolling(window=window, min_periods=window).mean()

    ratio = (rolling_mean.abs() / robust_sigma).fillna(0.0)
    exceeds = (ratio > float(sigma_multiplier)).to_numpy(dtype=bool)

    flags = np.zeros(len(out), dtype=bool)
    run_start: int | None = None
    for idx, active in enumerate(exceeds):
        if active and run_start is None:
            run_start = idx
        elif not active and run_start is not None:
            if (idx - run_start) >= min_consecutive:
                # Include the leading window points that formed the shift onset.
                onset = max(0, run_start - window + 1)
                flags[onset:idx] = True
            run_start = None
    if run_start is not None and (len(exceeds) - run_start) >= min_consecutive:
        onset = max(0, run_start - window + 1)
        flags[onset : len(exceeds)] = True

    out["levelshift_score"] = np.round(ratio.to_numpy(dtype=float), 4)
    out["levelshift_flag"] = flags
    return out
