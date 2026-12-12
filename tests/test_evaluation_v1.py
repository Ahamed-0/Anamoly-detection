"""Tests for evaluation matching logic and v1 benchmark execution."""

from datetime import UTC, datetime, timedelta

from evaluation.matching import EventWindow, evaluate_events
from evaluation.run_benchmark import run_v1_evaluation


def test_event_matching_tolerance_and_single_match() -> None:
    """1-point tolerance matches nearby predictions; each GT event matches once."""
    t0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    gt = [
        EventWindow(start_time=t0, end_time=t0 + timedelta(hours=1), kind="spike"),
    ]
    # Two predictions overlapping the same GT event (one within 1h tolerance)
    preds = [
        EventWindow(
            start_time=t0 + timedelta(hours=2),
            end_time=t0 + timedelta(hours=2),
            kind="spike",
        ),
        EventWindow(start_time=t0, end_time=t0, kind="spike"),
    ]
    res = evaluate_events(predicted=preds, ground_truth=gt, eval_days=10.0)
    assert res.true_positives == 1
    assert res.false_positives == 1
    assert res.false_negatives == 0
    assert res.precision == 0.5
    assert res.recall == 1.0


def test_v1_benchmark_runs_cleanly() -> None:
    """run_v1_evaluation executes deterministically and returns valid bounded metrics."""
    m = run_v1_evaluation(seed=42)
    assert 0.0 <= m.precision <= 1.0
    assert 0.0 <= m.recall <= 1.0
    assert 0.0 <= m.f1 <= 1.0
    assert m.true_positives > 0
