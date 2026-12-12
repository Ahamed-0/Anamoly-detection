"""Feedback loop experiment: simulate labelling alerts, run tuner, re-evaluate."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from app.detection.pipeline import run_detection_pipeline
from app.feedback.tuner import LabelledAlert, compute_tuning_decision
from app.simulator.generator import generate_synthetic_series
from evaluation.matching import (
    EvaluationMetrics,
    EventWindow,
    evaluate_events,
    ground_truth_df_to_windows,
)
from evaluation.run_benchmark import DEFAULT_SEEDS


@dataclass(frozen=True)
class FeedbackExperimentRow:
    """Before vs after feedback tuning comparison for one seed."""

    seed: int
    initial_k: float
    tuned_k: float
    suppressed_slots_count: int
    before: EvaluationMetrics
    after: EvaluationMetrics


def _overlaps_any_gt(
    pred: EventWindow,
    gt_windows: list[EventWindow],
    tolerance_hours: int = 1,
) -> bool:
    """Return True if predicted event overlaps any ground-truth event within tolerance."""
    tol = timedelta(hours=tolerance_hours)
    for gt in gt_windows:
        if pred.start_time <= (gt.end_time + tol) and pred.end_time >= (gt.start_time - tol):
            return True
    return False


def run_feedback_experiment(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    initial_k: float = 2.6,
    warmup_days: int = 18,
) -> list[FeedbackExperimentRow]:
    """Simulate a sensitive initial configuration (k=2.6), label alerts from GT,
    apply nightly feedback tuning, and measure FP rate and F1 before vs after.
    """
    rows: list[FeedbackExperimentRow] = []
    eval_days = float(90 - warmup_days)

    for seed in seeds:
        sim = generate_synthetic_series(
            profile_name="web_traffic",
            days=90,
            seed=seed,
            n_anomalies=16,
        )
        df = sim.readings_df
        # Inject recurring benign Tuesday 3 AM batch-job traffic spikes (4 weeks)
        # so the tuner has realistic false positives + slot suppression to learn from.
        rng = np.random.default_rng(seed + 1000)
        tuesday_3am_mask = (
            (pd.to_datetime(df["time"], utc=True).dt.day_of_week == 1)
            & (pd.to_datetime(df["time"], utc=True).dt.hour == 3)
            & (
                pd.to_datetime(df["time"], utc=True)
                >= pd.Timestamp(df["time"].min()) + timedelta(days=warmup_days)
            )
        )
        tue_indices = df.index[tuesday_3am_mask].tolist()[:4]
        for idx in tue_indices:
            df.loc[idx, "value"] = float(df.loc[idx, "value"]) + float(rng.uniform(220.0, 290.0))

        score_start = pd.Timestamp(df["time"].min()) + timedelta(days=warmup_days)
        gt_windows = ground_truth_df_to_windows(sim.ground_truth_df)

        before_res = run_detection_pipeline(
            readings_df=df,
            k=initial_k,
            score_start_time=score_start.to_pydatetime(),
            cold_start_min_days=14,
            seed=seed,
            rolling_chunk_days=7,
        )
        before_preds = [
            EventWindow(start_time=i.start_time, end_time=i.end_time, kind=i.kind)
            for i in before_res.incidents
        ]
        before_metrics = evaluate_events(
            predicted=before_preds, ground_truth=gt_windows, eval_days=eval_days
        )

        # Simulate operator feedback labelling against ground truth.
        labelled = [
            LabelledAlert(
                status="confirmed" if _overlaps_any_gt(p, gt_windows) else "false_positive",
                start_time=p.start_time,
            )
            for p in before_preds
        ]
        decision = compute_tuning_decision(current_k=initial_k, labelled_alerts=labelled)
        suppressed = {(wd, hr) for wd, hr, _ in decision.slots_to_suppress}

        after_res = run_detection_pipeline(
            readings_df=df,
            k=decision.new_k,
            score_start_time=score_start.to_pydatetime(),
            cold_start_min_days=14,
            suppressed_slots=suppressed,
            seed=seed,
            rolling_chunk_days=7,
        )
        after_preds = [
            EventWindow(start_time=i.start_time, end_time=i.end_time, kind=i.kind)
            for i in after_res.incidents
        ]
        after_metrics = evaluate_events(
            predicted=after_preds, ground_truth=gt_windows, eval_days=eval_days
        )

        rows.append(
            FeedbackExperimentRow(
                seed=seed,
                initial_k=initial_k,
                tuned_k=decision.new_k,
                suppressed_slots_count=len(suppressed),
                before=before_metrics,
                after=after_metrics,
            )
        )
    return rows


if __name__ == "__main__":
    exp_rows = run_feedback_experiment()
    for r in exp_rows:
        print(
            f"Seed {r.seed}: k {r.initial_k:.2f} -> {r.tuned_k:.2f} "
            f"(suppressed={r.suppressed_slots_count}) | "
            f"FP rate {r.before.fp_rate:.3f} -> {r.after.fp_rate:.3f} | "
            f"F1 {r.before.f1:.3f} -> {r.after.f1:.3f}"
        )
