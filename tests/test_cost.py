"""Tests for cost accounting (ТЗ §2.5, DoD п.8)."""
from __future__ import annotations

import pytest

from app.cost import (
    DEFAULT_TARIFFS,
    UnknownTariffError,
    cost_rub,
    cost_rub_or_none,
    cost_usd,
    get_tariff,
    usd_rub_rate,
)


def test_tariff_lookup_exact_and_wildcard():
    tariff = get_tariff("deepseek", "deepseek-chat")
    assert tariff.input_per_1m == 0.30
    assert "deepseek.com" in tariff.source

    local = get_tariff("ollama", "qwen2.5:1.5b")
    assert (local.input_per_1m, local.output_per_1m) == (0.0, 0.0)


def test_unknown_provider_and_model_raise():
    with pytest.raises(UnknownTariffError):
        get_tariff("acme-llm", "anything")
    with pytest.raises(UnknownTariffError):
        get_tariff("deepseek", "deepseek-nonexistent")


def test_cost_usd_arithmetic_is_exact():
    # 1M prompt + 1M completion at listed prices.
    assert cost_usd(1_000_000, 0, "deepseek", "deepseek-chat") == pytest.approx(0.30)
    assert cost_usd(0, 1_000_000, "deepseek", "deepseek-chat") == pytest.approx(1.20)
    assert cost_usd(500_000, 250_000, "deepseek", "deepseek-chat") == pytest.approx(0.45)


def test_cost_rub_uses_rate_and_default_from_config():
    assert cost_rub(1_000_000, 0, "deepseek", "deepseek-chat", rate=100) == pytest.approx(30.0)
    assert 0 < cost_rub(850, 400, "deepseek", "deepseek-chat") < 1
    assert usd_rub_rate() > 0


def test_zero_tokens_or_unknown_tariff_give_none_not_zero():
    assert cost_rub_or_none(0, 0, "deepseek", "deepseek-chat") is None
    assert cost_rub_or_none(850, 400, "deepseek", "deepseek-unknown") is None
    assert cost_rub_or_none(850, 400, "deepseek", "deepseek-chat") is not None


def test_tariffs_document_their_source():
    for provider, models in DEFAULT_TARIFFS.items():
        for model, tariff in models.items():
            assert tariff.source, f"{provider}/{model} has no price-list source"


def test_cost_report_summarize_and_projection():
    from scripts.cost_report import summarize

    rows = [
        # 1M input, 1M output at deepseek-chat prices -> 1.50 USD -> 120 ₽ at 80 ₽/$
        {
            "model": {"provider": "deepseek", "name": "deepseek-chat"},
            "tokens": {"prompt": 1_000_000, "completion": 1_000_000},
            "cost_rub": 120.0,
        },
        {
            "model": {"provider": "ollama", "name": "qwen2.5:1.5b"},
            "tokens": {"prompt": 800, "completion": 200},
            "cost_rub": 0.0,
        },
        # deterministic tool call: no LLM spend
        {
            "model": {"provider": "deepseek", "name": "deepseek-chat"},
            "tokens": {"prompt": 0, "completion": 0},
            "cost_rub": None,
        },
        # LLM answer without a tariff
        {
            "model": {"provider": "acme", "name": "mystery"},
            "tokens": {"prompt": 10, "completion": 10},
            "cost_rub": None,
        },
    ]

    result = summarize(rows)

    assert result["traces"] == 4
    assert result["answers_with_llm"] == 3
    assert result["answers_without_tariff"] == 1
    assert result["cost_rub_total"] == pytest.approx(120.0)

    by_key = {(p["provider"], p["model"]): p for p in result["providers"]}
    deepseek = by_key[("deepseek", "deepseek-chat")]
    assert deepseek["cost_rub_per_1000_answers"] == pytest.approx(120_000.0)
    assert deepseek["requests"] == 2 and deepseek["answers"] == 1
    assert by_key[("ollama", "qwen2.5:1.5b")]["cost_rub_per_1000_answers"] == 0.0
    assert by_key[("acme", "mystery")]["answers"] == 1


def test_cost_report_reads_real_trace_file(tmp_path):
    from scripts.cost_report import load_traces

    path = tmp_path / "traces.jsonl"
    path.write_text(
        '{"tokens": {"prompt": 10, "completion": 5}, "model": {"provider": "x"}}\n'
        "not-json\n"
        "\n",
        encoding="utf-8",
    )

    rows, broken = load_traces(path)
    assert len(rows) == 1
    assert broken == 1

    with pytest.raises(FileNotFoundError):
        load_traces(tmp_path / "absent.jsonl")
