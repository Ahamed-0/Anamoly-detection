"""Adaptive feedback tuner adjusting k_multiplier and suppressed_slots nightly."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.db import DbClient
from app.repositories.anomalies import AnomalyRepository
from app.repositories.readings import MetricRepository
from app.repositories.thresholds import ThresholdRepository

MIN_K = 2.5
MAX_K = 6.0


@dataclass(frozen=True)
class LabelledAlert:
    """Minimal labelled anomaly record consumed by pure tuning logic."""

    status: str  # 'confirmed' or 'false_positive'
    start_time: datetime


@dataclass(frozen=True)
class TuningDecision:
    """Computed threshold and slot-suppression decision for a single metric."""

    old_k: float
    new_k: float
    k_changed: bool
    reason: str
    slots_to_suppress: list[tuple[int, int, str]]
    total_labelled: int
    confirmed_count: int
    fp_count: int
    fp_rate: float


def compute_tuning_decision(
    current_k: float,
    labelled_alerts: list[LabelledAlert],
) -> TuningDecision:
    """Compute k_multiplier update and slot suppressions from 14-day feedback.

    Rules:
    - >= 10 labelled alerts and FP rate > 50%: k += 0.5 (max 6.0)
    - >= 5 confirmed and FP rate < 10%: k -= 0.25 (min 2.5)
    - Any (weekday, hour) slot with >= 3 false positives and 0 confirmed: suppress slot
    """
    confirmed_count = sum(1 for a in labelled_alerts if a.status == "confirmed")
    fp_count = sum(1 for a in labelled_alerts if a.status == "false_positive")
    total_labelled = confirmed_count + fp_count
    fp_rate = (fp_count / total_labelled) if total_labelled > 0 else 0.0

    new_k = float(current_k)
    reason = "No threshold change criteria met."

    if total_labelled >= 10 and fp_rate > 0.50:
        candidate = min(MAX_K, round(current_k + 0.5, 4))
        if candidate > current_k:
            new_k = candidate
            reason = (
                f"High false-positive rate ({fp_rate:.1%}, {fp_count}/{total_labelled} FP); "
                f"increased k from {current_k:.2f} to {new_k:.2f}."
            )
        else:
            reason = f"High false-positive rate ({fp_rate:.1%}), already at maximum k={MAX_K:.2f}."
    elif confirmed_count >= 5 and fp_rate < 0.10:
        candidate = max(MIN_K, round(current_k - 0.25, 4))
        if candidate < current_k:
            new_k = candidate
            reason = (
                f"Low false-positive rate ({fp_rate:.1%}, {confirmed_count} confirmed); "
                f"decreased k from {current_k:.2f} to {new_k:.2f}."
            )
        else:
            reason = f"Low false-positive rate ({fp_rate:.1%}), already at minimum k={MIN_K:.2f}."

    # Check per-(weekday, hour) slot counts.
    slot_counts: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    for alert in labelled_alerts:
        dt = (
            alert.start_time.replace(tzinfo=UTC)
            if alert.start_time.tzinfo is None
            else alert.start_time.astimezone(UTC)
        )
        slot = (dt.weekday(), dt.hour)
        if alert.status == "confirmed":
            slot_counts[slot][0] += 1
        elif alert.status == "false_positive":
            slot_counts[slot][1] += 1

    slots_to_suppress: list[tuple[int, int, str]] = []
    for (wd, hr), (conf_n, fp_n) in sorted(slot_counts.items()):
        if fp_n >= 3 and conf_n == 0:
            slots_to_suppress.append(
                (
                    wd,
                    hr,
                    f"Auto-suppressed slot (weekday={wd}, hour={hr}): "
                    f"{fp_n} false positives and 0 confirmed in last 14 days.",
                )
            )

    return TuningDecision(
        old_k=float(current_k),
        new_k=float(new_k),
        k_changed=abs(new_k - current_k) > 1e-9,
        reason=reason,
        slots_to_suppress=slots_to_suppress,
        total_labelled=total_labelled,
        confirmed_count=confirmed_count,
        fp_count=fp_count,
        fp_rate=round(fp_rate, 4),
    )


def tune_metric_thresholds(
    db: DbClient,
    metric_id: int,
    lookback_days: int = 14,
    now: datetime | None = None,
) -> TuningDecision:
    """Evaluate last 14 days of feedback for a metric and persist threshold/slot updates."""
    ref_now = now or datetime.now(UTC)
    since = ref_now - timedelta(days=lookback_days)

    threshold_repo = ThresholdRepository(db)
    anomaly_repo = AnomalyRepository(db)

    threshold = threshold_repo.get_or_create_threshold(metric_id)
    labelled = anomaly_repo.get_labelled_anomalies_since(metric_id=metric_id, since=since)
    alerts = [LabelledAlert(status=a.status, start_time=a.start_time) for a in labelled]

    decision = compute_tuning_decision(
        current_k=float(threshold.k_multiplier),
        labelled_alerts=alerts,
    )

    if decision.k_changed:
        threshold_repo.update_threshold(
            metric_id=metric_id,
            new_k=decision.new_k,
            reason=decision.reason,
        )

    for wd, hr, slot_reason in decision.slots_to_suppress:
        threshold_repo.add_suppressed_slot(
            metric_id=metric_id,
            weekday=wd,
            hour=hr,
            reason=slot_reason,
        )

    return decision


def tune_all_metrics(
    db: DbClient,
    lookback_days: int = 14,
    now: datetime | None = None,
) -> dict[int, TuningDecision]:
    """Run feedback tuner across all registered metrics."""
    metric_repo = MetricRepository(db)
    metrics, _ = metric_repo.list_metrics(limit=1000, offset=0)
    results: dict[int, TuningDecision] = {}
    for m in metrics:
        results[m.metric_id] = tune_metric_thresholds(
            db=db,
            metric_id=m.metric_id,
            lookback_days=lookback_days,
            now=now,
        )
    return results
