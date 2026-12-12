"""Full benchmark comparing fixed-threshold baseline, single detectors, and ensemble."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from app.detection.incidents import merge_incidents
from app.detection.pipeline import ALL_DETECTORS, run_detection_pipeline
from app.simulator.generator import ProfileName, generate_synthetic_series
from evaluation.matching import (
    EvaluationMetrics,
    EventWindow,
    evaluate_events,
    ground_truth_df_to_windows,
)

DEFAULT_SEEDS = (42, 101, 202)


@dataclass(frozen=True)
class MethodSummary:
    """Aggregated metrics (mean +- std across seeds) for one detector configuration."""

    name: str
    per_seed: list[EvaluationMetrics]
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    f1_mean: float
    f1_std: float
    delay_mean: float | None
    alerts_per_day_mean: float
    fp_rate_mean: float


def run_fixed_threshold_baseline(
    readings_df: pd.DataFrame,
    score_start_time: pd.Timestamp,
    n_std: float = 3.0,
) -> list[EventWindow]:
    """Global mean +- 3*std baseline fit strictly on training window."""
    df = readings_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    train = df[df["time"] < score_start_time]
    score = df[df["time"] >= score_start_time].copy()

    mean_val = float(train["value"].mean())
    std_val = max(float(train["value"].std(ddof=1)), 1e-6)
    z = (score["value"].astype(float) - mean_val) / std_val

    score["expected"] = mean_val
    score["residual"] = score["value"].astype(float) - mean_val
    score["zscore_abs"] = z.abs()
    score["is_flagged"] = score["zscore_abs"] > n_std
    score["ensemble_score"] = score["zscore_abs"]
    score["detectors_triggered"] = [["fixed-3std"] if f else [] for f in score["is_flagged"]]
    score["kind"] = np.where(score["residual"] >= 0, "spike", "drop")

    incidents = merge_incidents(score, k=n_std, min_duration_points=1, granularity_minutes=60)
    return [
        EventWindow(start_time=i.start_time, end_time=i.end_time, kind=i.kind) for i in incidents
    ]


def aggregate_seed_metrics(name: str, per_seed: list[EvaluationMetrics]) -> MethodSummary:
    """Compute mean and std across multiple evaluation seeds."""
    precs = [m.precision for m in per_seed]
    recs = [m.recall for m in per_seed]
    f1s = [m.f1 for m in per_seed]
    delays = [
        m.mean_detection_delay_hours for m in per_seed if m.mean_detection_delay_hours is not None
    ]
    apds = [m.alerts_per_day for m in per_seed]
    fprs = [m.fp_rate for m in per_seed]

    return MethodSummary(
        name=name,
        per_seed=per_seed,
        precision_mean=round(float(np.mean(precs)), 4),
        precision_std=round(float(np.std(precs)), 4),
        recall_mean=round(float(np.mean(recs)), 4),
        recall_std=round(float(np.std(recs)), 4),
        f1_mean=round(float(np.mean(f1s)), 4),
        f1_std=round(float(np.std(f1s)), 4),
        delay_mean=round(float(np.mean(delays)), 3) if delays else None,
        alerts_per_day_mean=round(float(np.mean(apds)), 4),
        fp_rate_mean=round(float(np.mean(fprs)), 4),
    )


def evaluate_configuration(
    name: str,
    enabled_detectors: set[str] | None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    profile: ProfileName = "web_traffic",
    k: float = 3.5,
    warmup_days: int = 18,
    use_fixed_baseline: bool = False,
) -> MethodSummary:
    """Run one detector configuration across all seeds."""
    results: list[EvaluationMetrics] = []
    eval_days = float(90 - warmup_days)

    for seed in seeds:
        sim = generate_synthetic_series(
            profile_name=profile,
            days=90,
            seed=seed,
            n_anomalies=16,
        )
        df = sim.readings_df
        score_start = pd.Timestamp(df["time"].min()) + timedelta(days=warmup_days)
        gt_windows = ground_truth_df_to_windows(sim.ground_truth_df)

        if use_fixed_baseline:
            preds = run_fixed_threshold_baseline(df, score_start_time=score_start)
        else:
            pipe_res = run_detection_pipeline(
                readings_df=df,
                k=k,
                min_duration_points=1,
                granularity_minutes=60,
                score_start_time=score_start.to_pydatetime(),
                cold_start_min_days=14,
                enabled_detectors=enabled_detectors,
                seed=seed,
                rolling_chunk_days=7,
            )
            preds = [
                EventWindow(start_time=i.start_time, end_time=i.end_time, kind=i.kind)
                for i in pipe_res.incidents
            ]

        results.append(
            evaluate_events(predicted=preds, ground_truth=gt_windows, eval_days=eval_days)
        )

    return aggregate_seed_metrics(name=name, per_seed=results)


def run_v1_evaluation(seed: int = 42, k: float = 3.5, warmup_days: int = 18) -> EvaluationMetrics:
    """Single-seed helper kept for backward compatibility with Phase 2 tests."""
    summary = evaluate_configuration(
        name="z-score-v1",
        enabled_detectors={"z-score"},
        seeds=(seed,),
        k=k,
        warmup_days=warmup_days,
    )
    return summary.per_seed[0]


def run_full_benchmark(seeds: tuple[int, ...] = DEFAULT_SEEDS) -> list[MethodSummary]:
    """Compare fixed-threshold baseline, each detector alone, and full ensemble."""
    configs: list[tuple[str, set[str] | None, bool]] = [
        ("Fixed Baseline (mean +- 3 std)", None, True),
        ("Detector A: Robust Z-Score", {"z-score"}, False),
        ("Detector B: STL Residual", {"stl-residual"}, False),
        ("Detector C: Isolation Forest", {"isolation-forest"}, False),
        ("Detector D: Level Shift", {"level-shift"}, False),
        ("Detector E: Missing Gap", {"missing"}, False),
        ("Full Ensemble (4 value + missing)", set(ALL_DETECTORS), False),
    ]
    return [
        evaluate_configuration(
            name=label, enabled_detectors=det_set, seeds=seeds, use_fixed_baseline=fixed
        )
        for label, det_set, fixed in configs
    ]


if __name__ == "__main__":
    for row in run_full_benchmark():
        print(
            f"{row.name:36s} | P={row.precision_mean:.3f}+-{row.precision_std:.3f} "
            f"R={row.recall_mean:.3f}+-{row.recall_std:.3f} "
            f"F1={row.f1_mean:.3f}+-{row.f1_std:.3f} "
            f"Delay={row.delay_mean}h Alerts/d={row.alerts_per_day_mean:.3f}"
        )
