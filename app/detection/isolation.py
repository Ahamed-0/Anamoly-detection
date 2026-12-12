"""Detector C: Isolation Forest on engineered residual and temporal features."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "residual",
    "rolling_mean_6",
    "rolling_std_6",
    "rate_of_change",
    "hour",
    "weekday",
]


def build_isolation_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic 6-feature matrix for Isolation Forest."""
    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work = work.sort_values("time").reset_index(drop=True)

    residual = (work["value"].astype(float) - work["expected"].astype(float)).astype(float)
    rolling_mean_6 = residual.rolling(window=6, min_periods=1).mean()
    rolling_std_6 = residual.rolling(window=6, min_periods=1).std(ddof=0).fillna(0.0)
    rate_of_change = residual.diff().fillna(0.0)
    hour = work["time"].dt.hour.astype(float)
    weekday = work["time"].dt.day_of_week.astype(float)

    return pd.DataFrame(
        {
            "residual": residual,
            "rolling_mean_6": rolling_mean_6,
            "rolling_std_6": rolling_std_6,
            "rate_of_change": rate_of_change,
            "hour": hour,
            "weekday": weekday,
        }
    )


def detect_isolation_forest(
    score_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    contamination: float = 0.015,
    random_state: int = 42,
) -> pd.DataFrame:
    """Score points using IsolationForest fit on training features (or score features)."""
    out = score_df.copy()
    if out.empty:
        out["iforest_score"] = pd.Series(dtype=float)
        out["iforest_flag"] = pd.Series(dtype=bool)
        return out

    if not (0.001 <= contamination <= 0.1):
        raise ValueError("contamination must be between 0.001 and 0.1.")

    x_score = build_isolation_features(out)[FEATURE_COLUMNS].to_numpy(dtype=float)
    if train_df is not None and len(train_df) >= 24:
        x_train = build_isolation_features(train_df)[FEATURE_COLUMNS].to_numpy(dtype=float)
    else:
        x_train = x_score

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(x_train)

    # Negate decision_function so higher positive score indicates stronger anomaly.
    raw_scores = -model.decision_function(x_score)
    preds = model.predict(x_score)

    out["iforest_score"] = np.round(raw_scores, 6)
    out["iforest_flag"] = preds == -1
    return out
