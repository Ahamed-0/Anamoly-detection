"""Layer 2: Optional provider-agnostic LLM narrative generator with guardrails."""

import json
import logging
from typing import Protocol

import httpx

from app.config import Settings, get_settings
from app.explain.guard import validate_narrative
from app.explain.templates import ExplanationFacts

logger = logging.getLogger(__name__)


class LLMProvider(Protocol):
    """Protocol for pluggable LLM narrative adapters."""

    def generate(self, system_prompt: str, user_prompt: str, timeout_seconds: float) -> str:
        """Generate a short narrative string from prompts."""


class FakeLLMProvider:
    """Deterministic fake LLM provider for unit tests."""

    def __init__(
        self, response_text: str | None = None, raise_error: Exception | None = None
    ) -> None:
        self.response_text = response_text
        self.raise_error = raise_error
        self.calls: list[dict[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, timeout_seconds: float) -> str:
        """Return canned output or raise configured exception."""
        self.calls.append({"system": system_prompt, "user": user_prompt})
        if self.raise_error is not None:
            raise self.raise_error
        if self.response_text is not None:
            return self.response_text

        facts = json.loads(user_prompt)
        metric = facts["metric_name"]
        kind = facts["kind"]
        dev = abs(float(facts.get("deviation_pct") or 0.0))
        obs = facts.get("observed")
        exp = facts.get("expected")
        if kind == "missing":
            return (
                f"{metric} had {facts['duration_points']} missing readings around "
                f"{facts['weekday_name']} {facts['hour_label']}. "
                "Check the upstream ingestion pipeline for outages."
            )
        return (
            f"{metric} experienced a {kind} of {dev:.1f}% "
            f"(observed {obs:.1f} vs expected {exp:.1f}). "
            "Check recent deployments or upstream traffic changes."
        )


class OpenAICompatibleProvider:
    """HTTP adapter for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1/chat/completions",
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str, timeout_seconds: float) -> str:
        """Call chat completions endpoint with retries and strict timeout."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 140,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        last_exc: Exception | None = None
        for _ in range(self.max_retries):
            try:
                with httpx.Client(timeout=timeout_seconds) as client:
                    resp = client.post(self.base_url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return str(content).strip()
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"LLM request failed after retries: {last_exc}")


_SYSTEM_PROMPT = (
    "You are an SRE assistant. Rewrite the provided JSON anomaly facts into a clear, "
    "friendly 2-sentence summary plus one suggested first check. Use ONLY numbers and "
    "entities present in the JSON facts. Never invent metrics, services, or numbers."
)


def _resolve_provider(settings: Settings) -> LLMProvider | None:
    """Select configured provider adapter if enabled and credentialed."""
    if not settings.llm_enabled:
        return None
    provider_name = settings.llm_provider.strip().lower()
    if provider_name == "fake":
        return FakeLLMProvider()
    if provider_name == "openai" and settings.llm_api_key:
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
        )
    return None


def generate_guarded_narrative(
    facts: ExplanationFacts,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> str | None:
    """Generate and validate optional Layer-2 narrative; returns None on disable or failure."""
    cfg = settings or get_settings()
    if not cfg.llm_enabled and provider is None:
        return None

    active_provider = provider or _resolve_provider(cfg)
    if active_provider is None:
        return None

    facts_json = json.dumps(facts.to_json_dict(), default=str)
    try:
        candidate = active_provider.generate(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=facts_json,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "LLM narrative generation failed; falling back to Layer-1 template",
            extra={"error": str(exc)},
        )
        return None

    is_valid, reason = validate_narrative(candidate, facts)
    if not is_valid:
        logger.warning(
            "LLM narrative rejected by guard; discarding narrative",
            extra={"reason": reason},
        )
        return None

    return candidate
