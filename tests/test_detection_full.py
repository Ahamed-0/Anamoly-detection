"""Unit tests for Phase 3 pure detection modules (STL, IForest, LevelShift, Missing, Ensemble)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.detection.baseline import attach_baseline, fit_baseline
from app.detection.ensemble import combine_ensemble
from app.detection.isolation import detect_isolation_forest
from app.detection.levelshift import detect_levelshift
from app.detection.missing import detect_missing_gaps
from app.detection.pipeline import run_detection_pipeline
from app.detection.stl_residual import detect_stl_residual
from app.detection.zscore import detect_zscore
from app.simulator.generator import generate_synthetic_series


def _make_clean_series(days: int = 35, base: float = 500.0) -> pd.DataFrame:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    times = pd.date_range(start=start, periods=days * 24, freq="1h", tz="UTC")
    hours = times.hour.to_numpy(dtype=float)
    rng = np.random.default_rng(7)
    vals = base + 80.0 * np.sin(2.0 * np.pi * hours / 24.0) + rng.normal(0.0, 5.0, len(times))
    return pd.DataFrame({"time": times, "value": vals})


def test_stl_residual_flags_large_outlier() -> None:
    """STL residual detector isolates and flags a sharp spike."""
    df = _make_clean_series(days=30)
    train = df.iloc[: 21 * 24].copy()
    score = df.iloc[21 * 24 :].copy().reset_index(drop=True)
    score.loc[50, "value"] = float(score.loc[50, "value"]) + 400.0

    model = fit_baseline(train)
    score_b = attach_baseline(score, model)
    res = detect_stl_residual(score_b, k=3.5)
    assert bool(res.loc[50, "stl_flag"]) is True
    assert float(res.loc[50, "stl_zscore_abs"]) > 3.5


def test_isolation_forest_deterministic_and_invalid_contamination() -> None:
    """Isolation Forest returns continuous scores and validates contamination."""
    df = _make_clean_series(days=25)
    model = fit_baseline(df.iloc[: 16 * 24])
    train_b = attach_baseline(df.iloc[: 16 * 24], model)
    score_b = attach_baseline(df.iloc[16 * 24 :], model)
    score_b.loc[10, "value"] = 2000.0

    out1 = detect_isolation_forest(score_b, train_df=train_b, contamination=0.015, random_state=42)
    out2 = detect_isolation_forest(score_b, train_df=train_b, contamination=0.015, random_state=42)
    assert np.allclose(out1["iforest_score"], out2["iforest_score"])
    assert bool(out1.loc[10, "iforest_flag"]) is True

    with pytest.raises(ValueError, match="contamination"):
        detect_isolation_forest(score_b, contamination=0.5)


def test_levelshift_flags_sustained_shift() -> None:
    """Level shift requires >=6 consecutive points with rolling mean beyond +-2*robust_sigma."""
    df = _make_clean_series(days=25)
    model = fit_baseline(df.iloc[: 16 * 24])
    score_b = attach_baseline(df.iloc[16 * 24 :], model)
    # Inject a 10-hour sustained +80 shift
    score_b.loc[40:49, "value"] = score_b.loc[40:49, "value"] + 80.0

    res = detect_levelshift(score_b)
    assert res["levelshift_flag"].iloc[40:50].any()
    assert not res["levelshift_flag"].iloc[:30].any()


def test_missing_gap_detection() -> None:
    """Gaps of >=2 missing timestamps emit 'missing' incidents; 1-point gaps do not."""
    start = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    times = [
        start,
        start + timedelta(hours=1),
        # 1 missing hour at 02:00 -> ignored
        start + timedelta(hours=3),
        # 3 missing hours at 04:00, 05:00, 06:00 -> flagged
        start + timedelta(hours=7),
    ]
    df = pd.DataFrame({"time": times, "value": [10.0, 10.0, 10.0, 10.0]})
    incidents = detect_missing_gaps(df, granularity_minutes=60, min_missing_points=2)
    assert len(incidents) == 1
    assert incidents[0].kind == "missing"
    assert incidents[0].duration_points == 3
    assert incidents[0].start_time == start + timedelta(hours=4)
    assert incidents[0].end_time == start + timedelta(hours=6)


def test_ensemble_voting_and_extreme_override() -> None:
    """Ensemble requires >=2 votes or |z|>2k, and respects suppressed slots unless extreme."""
    t0 = datetime(2026, 2, 2, 10, 0, tzinfo=UTC)  # Monday 10 AM -> (0, 10)
    df = pd.DataFrame(
        {
            "time": [t0, t0 + timedelta(hours=1), t0 + timedelta(hours=2)],
            "weekday": [0, 0, 0],
            "hour": [10, 11, 12],
            "value": [150.0, 150.0, 300.0],
            "expected": [100.0, 100.0, 100.0],
            "mad": [5.0, 5.0, 5.0],
        }
    )
    df = detect_zscore(df, k=3.5)
    # Row 0: 1 vote (z=6.7, < 2*3.5=7.0) -> not flagged in multi-detector ensemble
    # Row 1: 2 votes (zscore + stl) -> flagged, unless (0, 11) is suppressed
    # Row 2: 1 vote but extreme (z > 2*3.5=7.0) -> flagged even if (0, 12) is suppressed
    df["stl_zscore_abs"] = [1.0, 4.0, 1.0]
    df["stl_flag"] = [False, True, False]
    df["iforest_score"] = [0.0, 0.0, 0.0]
    df["iforest_flag"] = [False, False, False]
    df["levelshift_score"] = [0.0, 0.0, 0.0]
    df["levelshift_flag"] = [False, False, False]

    res = combine_ensemble(df, k=3.5, suppressed_slots={(0, 11), (0, 12)})
    assert list(res["is_flagged"]) == [False, False, True]


def test_full_pipeline_on_synthetic_detects_all_kinds() -> None:
    """Full ensemble pipeline detects anomalies including missing gaps on 90-day series."""
    sim = generate_synthetic_series(profile_name="web_traffic", days=90, seed=42, n_anomalies=16)
    score_start = pd.Timestamp(sim.readings_df["time"].min()).to_pydatetime() + timedelta(days=18)
    res = run_detection_pipeline(
        readings_df=sim.readings_df,
        k=3.5,
        score_start_time=score_start,
        seed=42,
    )
    assert res.status == "ok"
    kinds = {inc.kind for inc in res.incidents}
    assert "missing" in kinds
    assert len(res.incidents) >= 10
