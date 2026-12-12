"""Pure detection pipeline orchestrator (v1 + full ensemble)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import pandas as pd

from app.detection.baseline import BaselineModel, attach_baseline, fit_baseline
from app.detection.ensemble import VALUE_DETECTORS, combine_ensemble
from app.detection.incidents import DetectedIncident, merge_incidents
from app.detection.isolation import detect_isolation_forest
from app.detection.levelshift import detect_levelshift
from app.detection.missing import detect_missing_gaps
from app.detection.stl_residual import detect_stl_residual
from app.detection.zscore import detect_zscore

ALL_DETECTORS = (*VALUE_DETECTORS, "missing")


@dataclass(frozen=True)
class PipelineResult:
    """Output of pure detection pipeline execution."""

    status: Literal["ok", "cold_start", "insufficient_data"]
    message: str
    baseline_model: BaselineModel | None
    scored_df: pd.DataFrame
    incidents: list[DetectedIncident]


def _score_window(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
    k: float,
    granularity_minutes: int,
    cold_start_min_days: int,
    suppressed_slots: set[tuple[int, int]] | None,
    enabled: set[str],
    seed: int,
) -> tuple[BaselineModel, pd.DataFrame]:
    """Score a contiguous scoring slice using strictly preceding train_df."""
    baseline_model = fit_baseline(train_df, cold_start_min_days=cold_start_min_days)
    if baseline_model.is_cold_start:
        return baseline_model, pd.DataFrame()

    train_with_base = attach_baseline(train_df, baseline_model)
    score_with_base = attach_baseline(score_df, baseline_model)

    z_df = detect_zscore(score_with_base, k=k)
    stl_df = detect_stl_residual(
        z_df,
        k=k,
        granularity_minutes=granularity_minutes,
        train_residuals=(train_with_base["value"] - train_with_base["expected"]).to_numpy(),
    )
    iso_df = detect_isolation_forest(
        stl_df,
        train_df=train_with_base,
        contamination=0.015,
        random_state=seed,
    )
    ls_df = detect_levelshift(iso_df)

    value_enabled = enabled.intersection(VALUE_DETECTORS)
    combined = combine_ensemble(
        ls_df,
        k=k,
        suppressed_slots=suppressed_slots,
        enabled_detectors=value_enabled,
    )
    return baseline_model, combined


def run_detection_pipeline(
    readings_df: pd.DataFrame,
    k: float = 3.5,
    min_duration_points: int = 1,
    granularity_minutes: int = 60,
    score_start_time: datetime | None = None,
    cold_start_min_days: int = 14,
    suppressed_slots: set[tuple[int, int]] | None = None,
    enabled_detectors: set[str] | None = None,
    seed: int = 42,
    rolling_chunk_days: int | None = 7,
    training_window_days: int = 28,
) -> PipelineResult:
    """Run full pure ensemble detection pipeline with optional rolling baseline refits.

    Strictly separates training data (time < chunk_start) from scored points so
    no future or current point leaks into its own baseline or Isolation Forest fit.
    """
    if readings_df.empty:
        return PipelineResult(
            status="insufficient_data",
            message="No readings available for detection.",
            baseline_model=None,
            scored_df=pd.DataFrame(),
            incidents=[],
        )

    df = readings_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    total_span_days = float((df["time"].max() - df["time"].min()).total_seconds() / 86400.0)
    if total_span_days < float(cold_start_min_days):
        return PipelineResult(
            status="cold_start",
            message=(
                f"Cold start: need at least {cold_start_min_days} days of history "
                f"(found {total_span_days:.2f} days)."
            ),
            baseline_model=None,
            scored_df=pd.DataFrame(),
            incidents=[],
        )

    if score_start_time is None:
        cutoff = df["time"].max() - pd.Timedelta(days=30)
        min_train_end = df["time"].min() + pd.Timedelta(days=cold_start_min_days)
        cutoff = max(cutoff, min_train_end)
    else:
        cutoff = pd.Timestamp(score_start_time)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")

    full_score_df = df[df["time"] >= cutoff].copy()
    if full_score_df.empty:
        return PipelineResult(
            status="insufficient_data",
            message="No readings found in the scoring window.",
            baseline_model=None,
            scored_df=pd.DataFrame(),
            incidents=[],
        )

    enabled = set(enabled_detectors) if enabled_detectors is not None else set(ALL_DETECTORS)

    # If scoring window exceeds rolling_chunk_days, refit baseline on trailing window
    # per chunk so slow trends do not cause late-window drift false positives.
    max_score_time = full_score_df["time"].max()
    if rolling_chunk_days is not None and rolling_chunk_days > 0:
        chunk_delta = pd.Timedelta(days=rolling_chunk_days)
    else:
        chunk_delta = (max_score_time - cutoff) + pd.Timedelta(seconds=1)

    chunk_start = cutoff
    latest_baseline: BaselineModel | None = None
    scored_parts: list[pd.DataFrame] = []

    while chunk_start <= max_score_time:
        chunk_end = chunk_start + chunk_delta
        chunk_score = df[(df["time"] >= chunk_start) & (df["time"] < chunk_end)].copy()
        if not chunk_score.empty:
            train_start = chunk_start - pd.Timedelta(days=training_window_days)
            chunk_train = df[(df["time"] >= train_start) & (df["time"] < chunk_start)].copy()
            # Ensure at least cold_start_min_days if trailing window was sparse.
            if (
                chunk_train.empty
                or float(
                    (chunk_train["time"].max() - chunk_train["time"].min()).total_seconds()
                    / 86400.0
                )
                < cold_start_min_days
            ):
                chunk_train = df[df["time"] < chunk_start].copy()

            b_model, s_df = _score_window(
                train_df=chunk_train,
                score_df=chunk_score,
                k=k,
                granularity_minutes=granularity_minutes,
                cold_start_min_days=cold_start_min_days,
                suppressed_slots=suppressed_slots,
                enabled=enabled,
                seed=seed,
            )
            if b_model.is_cold_start and latest_baseline is None:
                return PipelineResult(
                    status="cold_start",
                    message=b_model.message,
                    baseline_model=b_model,
                    scored_df=pd.DataFrame(),
                    incidents=[],
                )
            latest_baseline = b_model
            if not s_df.empty:
                scored_parts.append(s_df)
        chunk_start = chunk_end

    combined_scored = pd.concat(scored_parts, ignore_index=True) if scored_parts else pd.DataFrame()
    final_incidents: list[DetectedIncident] = []
    value_enabled = enabled.intersection(VALUE_DETECTORS)
    if value_enabled and not combined_scored.empty:
        final_incidents.extend(
            merge_incidents(
                combined_scored,
                k=k,
                min_duration_points=min_duration_points,
                granularity_minutes=granularity_minutes,
            )
        )
    if "missing" in enabled and not full_score_df.empty:
        initial_train = df[df["time"] < cutoff]
        prev_time = pd.Timestamp(initial_train["time"].max()) if not initial_train.empty else None
        final_incidents.extend(
            detect_missing_gaps(
                full_score_df,
                granularity_minutes=granularity_minutes,
                min_missing_points=2,
                k=k,
                baseline_model=latest_baseline,
                previous_time=prev_time,
            )
        )
    final_incidents.sort(key=lambda inc: inc.start_time)

    return PipelineResult(
        status="ok",
        message=(
            f"Scored {len(combined_scored)} points; detected {len(final_incidents)} incident(s)."
        ),
        baseline_model=latest_baseline,
        scored_df=combined_scored,
        incidents=final_incidents,
    )


def run_detection_v1(
    readings_df: pd.DataFrame,
    k: float = 3.5,
    min_duration_points: int = 1,
    granularity_minutes: int = 60,
    score_start_time: datetime | None = None,
    cold_start_min_days: int = 14,
    suppressed_slots: set[tuple[int, int]] | None = None,
) -> PipelineResult:
    """Backward-compatible v1 detection entry point (baseline + z-score only)."""
    return run_detection_pipeline(
        readings_df=readings_df,
        k=k,
        min_duration_points=min_duration_points,
        granularity_minutes=granularity_minutes,
        score_start_time=score_start_time,
        cold_start_min_days=cold_start_min_days,
        suppressed_slots=suppressed_slots,
        enabled_detectors={"z-score"},
        rolling_chunk_days=None,
    )
