"""Layer 1: Deterministic template-based anomaly explanations with SQL historical context."""

from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(frozen=True)
class ExplanationFacts:
    """Structured facts passed to both deterministic templates and optional LLM layer."""

    metric_name: str
    unit: str
    kind: str
    start_time: datetime
    end_time: datetime
    weekday_name: str
    hour_label: str
    hour_24: int
    observed: float | None
    expected: float | None
    deviation_pct: float | None
    duration_points: int
    duration_hours: float
    granularity_minutes: int
    detectors: list[str]
    severity: str
    score: float
    historical_context: str | None = None

    def to_json_dict(self) -> dict[str, object]:
        """Serialize facts to JSON-safe dictionary for LLM prompting."""
        data = asdict(self)
        data["start_time"] = self.start_time.isoformat()
        data["end_time"] = self.end_time.isoformat()
        return data


def format_hour_12(hour_24: int) -> str:
    """Format 0..23 hour into readable 12-hour label like '2 PM'."""
    if hour_24 == 0:
        return "12 AM"
    if hour_24 < 12:
        return f"{hour_24} AM"
    if hour_24 == 12:
        return "12 PM"
    return f"{hour_24 - 12} PM"


def format_duration(duration_points: int, granularity_minutes: int) -> str:
    """Format incident duration in human-readable hours or minutes."""
    total_minutes = duration_points * granularity_minutes
    if total_minutes % 60 == 0:
        hours = total_minutes // 60
        return f"{hours} hour" if hours == 1 else f"{hours} hours"
    return f"{total_minutes} minutes"


def build_historical_context(
    kind: str,
    deviation_pct: float | None,
    prior_max_abs_dev: float | None,
    lookback_days: int = 30,
) -> str | None:
    """Build SQL-backed historical comparison sentence when current event sets a record."""
    if kind == "missing" or deviation_pct is None:
        return None
    curr_abs = abs(deviation_pct)
    if curr_abs <= 0.0:
        return None
    if prior_max_abs_dev is None or curr_abs > prior_max_abs_dev:
        label_map = {
            "spike": "spike",
            "drop": "drop",
            "level_shift": "level shift",
        }
        noun = label_map.get(kind, "anomaly")
        return f"Largest {noun} in the last {lookback_days} days."
    return None


def build_explanation_facts(
    metric_name: str,
    unit: str,
    kind: str,
    start_time: datetime,
    end_time: datetime,
    observed: float | None,
    expected: float | None,
    deviation_pct: float | None,
    duration_points: int,
    granularity_minutes: int,
    detectors: list[str],
    severity: str,
    score: float,
    prior_max_abs_dev: float | None = None,
) -> ExplanationFacts:
    """Construct structured ExplanationFacts from an incident and metric metadata."""
    weekday_name = start_time.strftime("%A")
    hour_24 = int(start_time.hour)
    hour_label = format_hour_12(hour_24)
    duration_hours = round((duration_points * granularity_minutes) / 60.0, 2)
    hist_ctx = build_historical_context(
        kind=kind,
        deviation_pct=deviation_pct,
        prior_max_abs_dev=prior_max_abs_dev,
    )
    return ExplanationFacts(
        metric_name=metric_name,
        unit=unit,
        kind=kind,
        start_time=start_time,
        end_time=end_time,
        weekday_name=weekday_name,
        hour_label=hour_label,
        hour_24=hour_24,
        observed=observed,
        expected=expected,
        deviation_pct=deviation_pct,
        duration_points=duration_points,
        duration_hours=duration_hours,
        granularity_minutes=granularity_minutes,
        detectors=list(detectors),
        severity=severity,
        score=score,
        historical_context=hist_ctx,
    )


def render_template_explanation(facts: ExplanationFacts) -> str:
    """Render deterministic Layer-1 explanation for spike, drop, level_shift, or missing."""
    det_str = ", ".join(facts.detectors)
    sev_str = facts.severity.capitalize()
    dur_str = format_duration(facts.duration_points, facts.granularity_minutes)
    slot_str = f"{facts.weekday_name} {facts.hour_label}"

    if facts.kind == "missing":
        expected_note = f" (expected ~{facts.expected:.1f})" if facts.expected is not None else ""
        base = (
            f"{facts.metric_name} had {facts.duration_points} consecutive missing readings "
            f"starting at the {slot_str} slot{expected_note}, lasting {dur_str}. "
            f"Flagged by: {det_str}. Severity: {sev_str}."
        )
    else:
        obs_str = f"{facts.observed:.1f}" if facts.observed is not None else "N/A"
        exp_str = f"{facts.expected:.1f}" if facts.expected is not None else "N/A"
        dev_abs = abs(facts.deviation_pct) if facts.deviation_pct is not None else 0.0
        direction = "above" if (facts.deviation_pct or 0.0) >= 0.0 else "below"

        if facts.kind == "level_shift":
            base = (
                f"{facts.metric_name} shifted {dev_abs:.1f}% {direction} the normal "
                f"{slot_str} level (observed {obs_str}, expected {exp_str}), "
                f"persisting for {dur_str}. Flagged by: {det_str}. Severity: {sev_str}."
            )
        else:
            # Handles both 'spike' and 'drop' cleanly.
            base = (
                f"{facts.metric_name} was {dev_abs:.1f}% {direction} the normal "
                f"{slot_str} level (observed {obs_str}, expected {exp_str}), "
                f"lasting {dur_str}. Flagged by: {det_str}. Severity: {sev_str}."
            )

    if facts.historical_context:
        return f"{base} {facts.historical_context}"
    return base
