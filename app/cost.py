"""Cost accounting for LLM calls (ТЗ §2.5).

Prices are per 1M tokens in USD, taken from the provider's public price list;
the date and URL are stored next to each tariff so a number can be re-verified.
Roubles are a config constant (``cost.usd_rub_rate`` in config.yaml), not a live
FX feed — documented in README.

Assumption used for DeepSeek: cache-miss and peak-hour prices, i.e. the upper
bound. Traces do not distinguish cache hits, so quoting the ceiling is the honest
choice; the real bill can only be lower.

Unknown provider/model raises ``UnknownTariffError`` instead of silently
returning zero — a fabricated cost is worse than no cost.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config import get_settings

DEEPSEEK_PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing"
OPENAI_PRICING_URL = "https://openai.com/api/pricing/"
PRICING_CHECKED_ON = "2026-12-10"


@dataclass(frozen=True)
class Tariff:
    """USD per 1M tokens."""

    input_per_1m: float
    output_per_1m: float
    source: str
    note: str = ""


# Exact model names first; "*" is a provider-wide fallback (local models: 0).
DEFAULT_TARIFFS: dict[str, dict[str, Tariff]] = {
    "deepseek": {
        # Legacy alias still served by DeepSeek; billed at the flash price.
        "deepseek-chat": Tariff(
            0.30, 1.20, DEEPSEEK_PRICING_URL, "cache miss, peak hours (ceiling)"
        ),
        "deepseek-flash": Tariff(
            0.30, 1.20, DEEPSEEK_PRICING_URL, "cache miss, peak hours (ceiling)"
        ),
        "deepseek-v4-pro": Tariff(
            1.32, 3.96, DEEPSEEK_PRICING_URL, "cache miss, peak hours (ceiling)"
        ),
    },
    # Local inference: no API bill. Electricity/GPU time is out of scope, stated
    # explicitly in README so the comparison stays honest.
    "ollama": {"*": Tariff(0.0, 0.0, "local", "self-hosted, API bill = 0")},
}


class UnknownTariffError(RuntimeError):
    """Raised when a provider/model has no tariff entry."""


def get_tariff(provider: str, model: str) -> Tariff:
    provider = (provider or "").strip().lower()
    model = (model or "").strip()
    provider_tariffs = DEFAULT_TARIFFS.get(provider)
    if not provider_tariffs:
        raise UnknownTariffError(
            f"No tariff for provider {provider!r}. Add a dated entry to "
            f"app/cost.py DEFAULT_TARIFFS with the price-list URL."
        )
    if model in provider_tariffs:
        return provider_tariffs[model]
    if "*" in provider_tariffs:
        return provider_tariffs["*"]
    raise UnknownTariffError(
        f"No tariff for {provider}/{model!r}. Add a dated entry to "
        f"app/cost.py DEFAULT_TARIFFS with the price-list URL."
    )


def usd_rub_rate() -> float:
    return float(get_settings().cost_usd_rub_rate)


def cost_usd(prompt_tokens: int, completion_tokens: int, provider: str, model: str) -> float:
    tariff = get_tariff(provider, model)
    return (
        prompt_tokens / 1_000_000 * tariff.input_per_1m
        + completion_tokens / 1_000_000 * tariff.output_per_1m
    )


def cost_rub(
    prompt_tokens: int,
    completion_tokens: int,
    provider: str,
    model: str,
    rate: float | None = None,
) -> float:
    """Cost in roubles; ``rate`` defaults to ``cost.usd_rub_rate`` from config."""
    return cost_usd(prompt_tokens, completion_tokens, provider, model) * (
        rate if rate is not None else usd_rub_rate()
    )


def cost_rub_or_none(
    prompt_tokens: int, completion_tokens: int, provider: str, model: str
) -> float | None:
    """Trace helper: no tokens or no tariff means no number (``None``, never 0)."""
    if not prompt_tokens and not completion_tokens:
        return None
    try:
        return round(cost_rub(prompt_tokens, completion_tokens, provider, model), 6)
    except UnknownTariffError:
        return None
