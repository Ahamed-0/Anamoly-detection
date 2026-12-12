"""Verification guard for optional Layer 2 LLM narratives."""

import re

from app.explain.templates import ExplanationFacts

_NUMBER_RE = re.compile(r"(?<![A-Za-z_])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z_])")
_URL_OR_EMAIL_RE = re.compile(r"(https?://|www\.|\S+@\S+\.\S+)", re.IGNORECASE)
_CAP_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")

_ALLOWED_GENERAL_WORDS = {
    "the",
    "this",
    "that",
    "check",
    "verify",
    "inspect",
    "review",
    "alert",
    "traffic",
    "metric",
    "anomaly",
    "spike",
    "drop",
    "level",
    "shift",
    "missing",
    "data",
    "severity",
    "high",
    "medium",
    "low",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "am",
    "pm",
    "utc",
    "recent",
    "normal",
    "expected",
    "observed",
    "baseline",
    "upstream",
    "pipeline",
    "ingestion",
    "sensor",
    "service",
    "deployment",
    "deployments",
    "logs",
    "largest",
    "isolation",
    "forest",
    "residual",
    "stl",
    "score",
    "compared",
    "during",
    "investigate",
    "confirm",
    "around",
    "about",
    "approximately",
    "nearly",
    "roughly",
}


def _collect_allowed_numbers(facts: ExplanationFacts) -> list[float]:
    """Collect all numeric quantities present in ExplanationFacts."""
    nums: list[float] = [
        float(facts.duration_points),
        float(facts.duration_hours),
        float(facts.granularity_minutes),
        float(facts.score),
        float(facts.hour_24),
        float(facts.hour_24 % 12 or 12),
        float(facts.start_time.day),
        float(facts.start_time.year),
    ]
    if facts.observed is not None:
        nums.append(float(facts.observed))
    if facts.expected is not None:
        nums.append(float(facts.expected))
    if facts.deviation_pct is not None:
        nums.append(float(facts.deviation_pct))
        nums.append(abs(float(facts.deviation_pct)))
    if facts.historical_context:
        nums.append(30.0)
    return nums


def _number_matches_facts(candidate: float, allowed: list[float]) -> bool:
    """Check whether a candidate number matches a fact value within rounding tolerance."""
    for target in allowed:
        tol = max(0.6, 0.02 * abs(target))
        if abs(candidate - target) <= tol:
            return True
    return False


def validate_narrative(narrative: str, facts: ExplanationFacts) -> tuple[bool, str]:
    """Verify that an LLM narrative introduces no ungrounded numbers or new entities.

    Returns ``(True, "ok")`` when safe, or ``(False, reason)`` when discarded.
    """
    text = narrative.strip()
    if not text:
        return False, "Empty narrative."
    if len(text) > 600:
        return False, "Narrative exceeds length limit."
    if _URL_OR_EMAIL_RE.search(text):
        return False, "Narrative contains disallowed URL or email."

    allowed_nums = _collect_allowed_numbers(facts)
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(1).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            return False, f"Unparseable numeric token '{raw}'."
        if not _number_matches_facts(val, allowed_nums):
            return False, f"Ungrounded number '{raw}' not present in facts."

    # Check capitalized multi-letter tokens not at sentence start and not in facts.
    fact_tokens = {
        tok.lower()
        for tok in re.split(
            r"[^a-zA-Z0-9_-]+", f"{facts.metric_name} {facts.unit} {' '.join(facts.detectors)}"
        )
        if tok
    }
    allowed_caps = _ALLOWED_GENERAL_WORDS | fact_tokens | {facts.weekday_name.lower()}

    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        words = sentence.split()
        for idx, word in enumerate(words):
            clean = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9_-]+$", "", word)
            if not clean or not _CAP_ENTITY_RE.fullmatch(clean):
                continue
            # Allow normal sentence-initial capitalized words.
            if idx == 0:
                continue
            if clean.lower() not in allowed_caps:
                return False, f"Potentially ungrounded entity '{clean}' introduced."

    return True, "ok"
