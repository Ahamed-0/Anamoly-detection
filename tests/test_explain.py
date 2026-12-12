"""Unit tests for Layer 1 deterministic templates and Layer 2 guarded LLM narrative."""

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.config import Settings
from app.explain.guard import validate_narrative
from app.explain.narrative import (
    FakeLLMProvider,
    OpenAICompatibleProvider,
    _resolve_provider,
    generate_guarded_narrative,
)
from app.explain.templates import (
    build_explanation_facts,
    build_historical_context,
    render_template_explanation,
)


def test_layer1_templates_all_kinds_and_historical_context() -> None:
    """Templates render clearly for drop, spike, level_shift, and missing."""
    t0 = datetime(2026, 2, 10, 14, 0, tzinfo=UTC)  # Tuesday 2 PM

    drop_facts = build_explanation_facts(
        metric_name="web_traffic",
        unit="req/min",
        kind="drop",
        start_time=t0,
        end_time=t0 + timedelta(hours=2),
        observed=580.0,
        expected=1000.0,
        deviation_pct=-42.0,
        duration_points=3,
        granularity_minutes=60,
        detectors=["z-score", "level-shift"],
        severity="high",
        score=8.4,
        prior_max_abs_dev=25.0,
    )
    drop_text = render_template_explanation(drop_facts)
    assert "42.0% below" in drop_text
    assert "Tuesday 2 PM" in drop_text
    assert "3 hours" in drop_text
    assert "Largest drop in the last 30 days." in drop_text

    shift_facts = build_explanation_facts(
        metric_name="orders",
        unit="orders/hr",
        kind="level_shift",
        start_time=t0,
        end_time=t0 + timedelta(hours=6),
        observed=310.0,
        expected=240.0,
        deviation_pct=29.2,
        duration_points=7,
        granularity_minutes=60,
        detectors=["level-shift", "stl-residual"],
        severity="high",
        score=4.8,
        prior_max_abs_dev=40.0,
    )
    shift_text = render_template_explanation(shift_facts)
    assert "shifted 29.2% above" in shift_text
    assert "Largest" not in shift_text

    missing_facts = build_explanation_facts(
        metric_name="sensor_temp",
        unit="degC",
        kind="missing",
        start_time=t0,
        end_time=t0 + timedelta(hours=2),
        observed=None,
        expected=24.5,
        deviation_pct=-100.0,
        duration_points=3,
        granularity_minutes=60,
        detectors=["missing"],
        severity="medium",
        score=3.0,
    )
    missing_text = render_template_explanation(missing_facts)
    assert "3 consecutive missing readings" in missing_text
    assert build_historical_context("missing", -100.0, None) is None


def test_layer2_disabled_by_default_and_fake_provider_valid() -> None:
    """Layer 2 returns None when disabled, and returns guarded narrative when enabled."""
    t0 = datetime(2026, 2, 10, 14, 0, tzinfo=UTC)
    facts = build_explanation_facts(
        metric_name="web_traffic",
        unit="req/min",
        kind="spike",
        start_time=t0,
        end_time=t0 + timedelta(hours=1),
        observed=1600.0,
        expected=1000.0,
        deviation_pct=60.0,
        duration_points=2,
        granularity_minutes=60,
        detectors=["z-score", "stl-residual"],
        severity="high",
        score=7.5,
    )

    assert generate_guarded_narrative(facts, settings=Settings(llm_enabled=False)) is None

    fake = FakeLLMProvider()
    cfg = Settings(llm_enabled=True, llm_provider="fake")
    narrative = generate_guarded_narrative(facts, provider=fake, settings=cfg)
    assert narrative is not None
    assert "1600.0" in narrative
    assert len(fake.calls) == 1


def test_guard_rejects_hallucinated_numbers_entities_and_failures() -> None:
    """Guard discards narratives with ungrounded numbers, entities, URLs, or errors."""
    t0 = datetime(2026, 2, 10, 14, 0, tzinfo=UTC)
    facts = build_explanation_facts(
        metric_name="web_traffic",
        unit="req/min",
        kind="drop",
        start_time=t0,
        end_time=t0 + timedelta(hours=1),
        observed=580.0,
        expected=1000.0,
        deviation_pct=-42.0,
        duration_points=2,
        granularity_minutes=60,
        detectors=["z-score"],
        severity="medium",
        score=5.1,
    )

    bad_num = FakeLLMProvider(response_text="web_traffic dropped 99.5% to 123 due to high latency.")
    assert (
        generate_guarded_narrative(facts, provider=bad_num, settings=Settings(llm_enabled=True))
        is None
    )

    bad_entity = FakeLLMProvider(
        response_text="web_traffic dropped 42.0% because PaymentGatewayRedis crashed."
    )
    ok, reason = validate_narrative(
        "web_traffic dropped 42.0% because PaymentGatewayRedis crashed.", facts
    )
    assert ok is False
    assert "PaymentGatewayRedis" in reason
    assert (
        generate_guarded_narrative(facts, provider=bad_entity, settings=Settings(llm_enabled=True))
        is None
    )

    bad_url = FakeLLMProvider(response_text="Check https://example.com for details.")
    assert (
        generate_guarded_narrative(facts, provider=bad_url, settings=Settings(llm_enabled=True))
        is None
    )

    failing = FakeLLMProvider(raise_error=TimeoutError("LLM timed out"))
    assert (
        generate_guarded_narrative(facts, provider=failing, settings=Settings(llm_enabled=True))
        is None
    )


def test_openai_compatible_provider_and_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAICompatibleProvider handles mocked responses, retries, and resolver selection."""
    assert _resolve_provider(Settings(llm_enabled=False)) is None
    assert isinstance(
        _resolve_provider(Settings(llm_enabled=True, llm_provider="fake")),
        FakeLLMProvider,
    )
    assert isinstance(
        _resolve_provider(Settings(llm_enabled=True, llm_provider="openai", llm_api_key="sk-test")),
        OpenAICompatibleProvider,
    )
    assert (
        _resolve_provider(Settings(llm_enabled=True, llm_provider="openai", llm_api_key="")) is None
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "web_traffic dropped 42.0%."}}]},
        )

    orig_client = httpx.Client

    def fake_client_factory(*args: object, **kwargs: object) -> httpx.Client:
        return orig_client(transport=httpx.MockTransport(ok_handler))

    monkeypatch.setattr(httpx, "Client", fake_client_factory)
    provider = OpenAICompatibleProvider(api_key="sk-test", model="gpt-4o-mini", max_retries=1)
    out = provider.generate("sys", "user", timeout_seconds=2.0)
    assert "42.0%" in out

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    def err_client_factory(*args: object, **kwargs: object) -> httpx.Client:
        return orig_client(transport=httpx.MockTransport(err_handler))

    monkeypatch.setattr(httpx, "Client", err_client_factory)
    with pytest.raises(RuntimeError, match="failed after retries"):
        provider.generate("sys", "user", timeout_seconds=2.0)
