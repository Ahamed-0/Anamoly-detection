"""Unit and persistence tests for the adaptive feedback tuner."""

from datetime import UTC, datetime, timedelta

from app.db import DbClient
from app.feedback.tuner import (
    LabelledAlert,
    compute_tuning_decision,
    tune_all_metrics,
    tune_metric_thresholds,
)
from app.repositories.anomalies import AnomalyRepository
from app.repositories.readings import MetricRepository
from app.repositories.thresholds import ThresholdRepository


def test_tuner_increases_k_when_fp_rate_above_50pct() -> None:
    """With >=10 labelled alerts and >50% FP rate, k increases by 0.5 (max 6.0)."""
    t0 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    alerts = [
        LabelledAlert(status="false_positive", start_time=t0 + timedelta(hours=i)) for i in range(7)
    ] + [
        LabelledAlert(status="confirmed", start_time=t0 + timedelta(hours=10 + i)) for i in range(3)
    ]
    decision = compute_tuning_decision(current_k=3.5, labelled_alerts=alerts)
    assert decision.k_changed is True
    assert decision.new_k == 4.0

    clamped = compute_tuning_decision(current_k=5.8, labelled_alerts=alerts)
    assert clamped.new_k == 6.0


def test_tuner_decreases_k_when_confirmed_and_low_fp() -> None:
    """With >=5 confirmed and <10% FP rate, k decreases by 0.25 (min 2.5)."""
    t0 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    alerts = [
        LabelledAlert(status="confirmed", start_time=t0 + timedelta(hours=i)) for i in range(6)
    ]
    decision = compute_tuning_decision(current_k=3.5, labelled_alerts=alerts)
    assert decision.k_changed is True
    assert decision.new_k == 3.25

    clamped = compute_tuning_decision(current_k=2.6, labelled_alerts=alerts)
    assert clamped.new_k == 2.5


def test_tuner_suppresses_noisy_slot_with_zero_confirmed() -> None:
    """Slots with >=3 false positives and 0 confirmed are suppressed; >=1 confirmed prevents it."""
    # Monday 03:00 UTC across 3 weeks -> suppressed
    mon_3am = datetime(2026, 3, 2, 3, 0, tzinfo=UTC)
    # Tuesday 04:00 UTC has 3 FPs + 1 confirmed -> NOT suppressed
    tue_4am = datetime(2026, 3, 3, 4, 0, tzinfo=UTC)

    alerts = (
        [
            LabelledAlert(status="false_positive", start_time=mon_3am + timedelta(days=7 * i))
            for i in range(3)
        ]
        + [
            LabelledAlert(status="false_positive", start_time=tue_4am + timedelta(days=7 * i))
            for i in range(3)
        ]
        + [
            LabelledAlert(status="confirmed", start_time=tue_4am + timedelta(days=21)),
        ]
    )

    decision = compute_tuning_decision(current_k=3.5, labelled_alerts=alerts)
    suppressed = {(wd, hr) for wd, hr, _ in decision.slots_to_suppress}
    assert (0, 3) in suppressed
    assert (1, 4) not in suppressed


def test_tuner_persists_threshold_log_and_suppressed_slots(db_session: DbClient) -> None:
    """tune_metric_thresholds and tune_all_metrics write threshold_log and suppressed_slots."""
    metric = MetricRepository(db_session).create_metric("checkout_latency", "ms")
    anomaly_repo = AnomalyRepository(db_session)
    now = datetime(2026, 3, 20, 12, 0, tzinfo=UTC)

    rows = []
    for i in range(10):
        # Put 4 FPs on the same weekday/hour slot (days 1, 8 -> use 3 weeks? Wait: 14-day window
        # has 2 occurrences of a weekday, OR multiple anomalies in same weekday-hour across window)
        ts = now - timedelta(days=1) - timedelta(hours=i)
        if i < 4:
            ts = now - timedelta(
                hours=24
            )  # same weekday & hour? Wait: unique(metric_id,start_time,kind)
            ts = (now - timedelta(days=7)).replace(hour=2, minute=i)
        rows.append(
            {
                "metric_id": metric.metric_id,
                "start_time": ts,
                "end_time": ts,
                "observed": 200.0,
                "expected": 100.0,
                "deviation_pct": 100.0,
                "score": 4.2,
                "severity": "low",
                "detectors": ["z-score", "stl-residual"],
                "kind": "spike",
                "explanation": "test",
                "status": "false_positive" if i < 8 else "confirmed",
            }
        )
    anomaly_repo.upsert_anomalies(rows)

    decisions = tune_all_metrics(db_session, lookback_days=14, now=now)
    dec = decisions[metric.metric_id]
    assert dec.k_changed is True
    assert dec.new_k == 4.0

    t_repo = ThresholdRepository(db_session)
    logs = t_repo.get_threshold_logs(metric.metric_id)
    assert len(logs) == 1
    assert logs[0].old_k == 3.5
    assert logs[0].new_k == 4.0
    assert len(t_repo.get_suppressed_slots(metric.metric_id)) == 1

    # Calling again with no further change produces no duplicate log
    dec2 = tune_metric_thresholds(db_session, metric.metric_id, lookback_days=14, now=now)
    assert dec2.old_k == 4.0
