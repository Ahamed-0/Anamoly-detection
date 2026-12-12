"""Detector A: Robust z-score using seasonal median and floored MAD."""

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826


def detect_zscore(df: pd.DataFrame, k: float = 3.5) -> pd.DataFrame:
    """Compute robust z-scores and flag points where |z| > k.

    Requires columns: ``value``, ``expected``, ``mad``.
    """
    out = df.copy()
    residual = out["value"].astype(float) - out["expected"].astype(float)
    robust_sigma = MAD_TO_SIGMA * np.maximum(out["mad"].astype(float), 1e-6)
    zscore = residual / robust_sigma
    z_abs = np.abs(zscore)

    out["residual"] = residual
    out["robust_sigma"] = robust_sigma
    out["zscore"] = zscore
    out["zscore_abs"] = z_abs
    out["zscore_flag"] = z_abs > float(k)
    out["zscore_direction"] = np.where(
        zscore > 0.0,
        "spike",
        np.where(zscore < 0.0, "drop", "spike"),
    )
    return out
