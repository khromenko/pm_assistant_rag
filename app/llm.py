"""LLM invocation with a provider fallback chain (ТЗ §2.4).

Chain: primary provider -> providers from ``LLM_FALLBACK_PROVIDERS`` (comma
separated) -> local Ollama if configured there too. A failing provider does not
fail the request while another one can answer; the used provider and the
failures are returned so the trace records what actually happened.

Limits (``llm.max_tokens``, ``llm.timeout_s``) are applied by
``app.config.get_llm`` for every provider.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings


@dataclass
class LLMResult:
    response: Any
    provider: str
    fallbacks_used: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def used_fallback(self) -> bool:
        return bool(self.fallbacks_used)


def provider_chain() -> list[str]:
    settings = get_settings()
    primary = (settings.llm_provider or "").strip().lower()
    extras = [
        part.strip().lower()
        for part in (settings.llm_fallback_providers or "").split(",")
        if part.strip()
    ]
    chain: list[str] = []
    for provider in [primary, *extras]:
        if provider and provider not in chain:
            chain.append(provider)
    return chain


def invoke(messages, provider: str | None = None) -> LLMResult:
    """Call the first provider that answers; raise only if all of them fail."""
    from app.config import get_llm  # late import: tests patch app.config.get_llm

    settings = get_settings()
    chain = [provider] if provider else provider_chain()
    if not chain:
        raise RuntimeError("No LLM provider configured (LLM_PROVIDER is empty)")

    errors: list[str] = []
    tried: list[str] = []
    for candidate in chain:
        try:
            client = get_llm(provider=candidate)
            response = client.invoke(messages)
            return LLMResult(
                response=response,
                provider=candidate,
                fallbacks_used=tried,
                errors=errors,
            )
        except Exception as exc:  # noqa: BLE001 - try the next provider
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
            tried.append(candidate)

    raise RuntimeError(
        f"LLM call failed for all providers ({', '.join(chain)}): " + " | ".join(errors)
    )
