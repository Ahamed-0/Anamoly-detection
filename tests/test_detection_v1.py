"""Unit tests for pure Phase 2 detection modules: baseline, zscore, incidents, pipeline."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from app.detection.baseline import compute_robust_mad, fit_baseline
from app.detection.incidents import compute_severity, merge_incidents
from app.detection.pipeline import run_detection_v1
from app.detection.zscore import detect_zscore


def _make_hourly_df(days: int = 30, base: float = 100.0) -> pd.DataFrame:
    """Create a deterministic hourly DataFrame with mild daily pattern."""
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    times = pd.date_range(start=start, periods=days * 24, freq="1h", tz="UTC")
    hours = times.hour.to_numpy(dtype=float)
    vals = base + 20.0 * np.sin(2.0 * np.pi * hours / 24.0)
    return pd.DataFrame({"time": times, "value": vals})


def test_baseline_cold_start_under_14_days() -> None:
    """Training windows shorter than 14 days return cold_start."""
    df = _make_hourly_df(days=10)
    model = fit_baseline(df, cold_start_min_days=14)
    assert model.is_cold_start is True
    assert "Cold start" in model.message


def test_mad_floor_applies_to_constant_series() -> None:
    """Constant values still produce MAD >= max(0.05*|median|, 1e-6)."""
    vals = np.array([200.0, 200.0, 200.0, 200.0])
    mad = compute_robust_mad(vals, 200.0)
    assert mad == 10.0  # 0.05 * 200

    zero_vals = np.array([0.0, 0.0, 0.0, 0.0])
    assert compute_robust_mad(zero_vals, 0.0) == 1e-6


def test_baseline_hour_fallback_when_slot_has_fewer_than_4_samples() -> None:
    """With 15 days (~2 weeks), each weekday-hour slot has 2-3 samples -> falls back to hour."""
    df = _make_hourly_df(days=15)
    model = fit_baseline(df, cold_start_min_days=14)
    assert model.is_cold_start is False
    # Hour-of-day fallback has >=14 samples per hour
    assert (model.slot_table["n_samples"] >= 14).all()


def test_zscore_and_incident_merging_with_gap_tolerance() -> None:
    """Flagged points separated by 1 normal point merge into one incident."""
    df = _make_hourly_df(days=35, base=100.0)
    # Inject two spikes at index 800 and 802 (gap of 1 step at 801)
    df.loc[800, "value"] = 250.0
    df.loc[802, "value"] = 260.0

    cutoff = df.loc[720, "time"].to_pydatetime()
    res = run_detection_v1(df, k=3.5, score_start_time=cutoff)
    assert res.status == "ok"
    assert len(res.incidents) == 1
    inc = res.incidents[0]
    assert inc.kind == "spike"
    assert inc.duration_points == 2
    assert inc.start_time == df.loc[800, "time"].to_pydatetime()
    assert inc.end_time == df.loc[802, "time"].to_pydatetime()


def test_suppressed_slot_skipped_unless_extreme() -> None:
    """Suppressed (weekday, hour) slots ignore normal z>k alerts but keep z>2k."""
    df = _make_hourly_df(days=35, base=100.0)
    target_time = pd.Timestamp(df.loc[800, "time"])
    slot = (int(target_time.day_of_week), int(target_time.hour))
    cutoff = df.loc[720, "time"].to_pydatetime()

    # Moderate spike (~5 sigma -> suppressed when slot in suppressed_slots)
    df_mod = df.copy()
    expected_val = float(df_mod.loc[800, "value"])
    df_mod.loc[800, "value"] = expected_val * 1.38  # z around ~5 (< 2*3.5=7)
    res_suppressed = run_detection_v1(
        df_mod, k=3.5, score_start_time=cutoff, suppressed_slots={slot}
    )
    assert len(res_suppressed.incidents) == 0

    # Extreme spike (> 2*k = 7 sigma -> overrides suppression)
    df_ext = df.copy()
    df_ext.loc[800, "value"] = expected_val * 2.5
    res_extreme = run_detection_v1(df_ext, k=3.5, score_start_time=cutoff, suppressed_slots={slot})
    assert len(res_extreme.incidents) == 1


def test_severity_and_min_duration_filter() -> None:
    """Verify severity levels and min_duration_points filtering."""
    assert compute_severity(score=7.5, duration_points=1, k=3.5) == "high"
    assert compute_severity(score=4.0, duration_points=4, k=3.5) == "high"
    assert compute_severity(score=5.5, duration_points=1, k=3.5) == "medium"
    assert compute_severity(score=4.0, duration_points=2, k=3.5) == "medium"
    assert compute_severity(score=3.8, duration_points=1, k=3.5) == "low"

    t0 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    scored = pd.DataFrame(
        {
            "time": [t0, t0 + timedelta(hours=1), t0 + timedelta(hours=5)],
            "value": [200.0, 210.0, 220.0],
            "expected": [100.0, 100.0, 100.0],
            "mad": [5.0, 5.0, 5.0],
        }
    )
    scored = detect_zscore(scored, k=3.5)
    scored["is_flagged"] = True
    # Group 1 has 2 points; Group 2 has 1 point -> min_duration_points=2 drops Group 2.
    incidents = merge_incidents(scored, k=3.5, min_duration_points=2)
    assert len(incidents) == 1
    assert incidents[0].duration_points == 2
