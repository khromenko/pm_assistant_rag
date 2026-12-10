"""Tests for agent tools, router and weekly status (LLM mocked)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app import agent, rag


class DummyDoc:
    def __init__(self, doc_id, section, text, date="", version=""):
        self.page_content = text
        self.metadata = {
            "doc_id": doc_id,
            "section": section,
            "date": date,
            "version": version,
            "raw_text": text,
        }


@pytest.fixture(autouse=True)
def _clear_caches():
    rag.get_vectorstore.cache_clear()
    rag.get_embeddings.cache_clear()
    yield
    rag.get_vectorstore.cache_clear()
    rag.get_embeddings.cache_clear()


def test_get_open_risks_parses_table():
    res = agent.get_open_risks()
    assert res.tool == "get_open_risks"
    ids = {r["id"] for r in res.data["risks"]}
    assert {"R-01", "R-02", "R-03", "R-04", "R-05"} <= ids
    # owners present
    owners = {r["owner"] for r in res.data["risks"]}
    assert "Дмитрий Прохоров" in owners
    assert res.sources[0].doc_id == "03_risks.md"


def test_get_dependencies_parses_critical():
    res = agent.get_dependencies()
    assert res.tool == "get_dependencies"
    ids = {d["id"] for d in res.data["dependencies"]}
    assert "D-02" in ids  # blocking
    assert "D-04" in ids  # blocking
    assert res.sources[0].doc_id == "04_dependencies.md"


def test_route_deterministic_risks():
    res = agent.route("Какие открытые риски по проекту?")
    assert res.tool == "get_open_risks"


def test_route_deterministic_dependencies():
    res = agent.route("Какие зависимости между потоками критичны?")
    assert res.tool == "get_dependencies"


def test_route_deterministic_status():
    fake = MagicMock()
    report = (
        "# Статус\n1. Прогресс "
        "[08_status_2026-11-21.md, 1. Прогресс с прошлой недели]"
    )
    fake.invoke.return_value = MagicMock(content=report)
    fake_scored = [
        (DummyDoc("08_status_2026-11-21.md", "1", "x"), 0.9),
        (DummyDoc("03_risks.md", "r", "y"), 0.8),
        (DummyDoc("04_dependencies.md", "d", "z"), 0.7),
    ]
    with patch.object(agent, "retrieve", return_value=fake_scored), patch(
        "app.config.get_llm", return_value=fake
    ):
        res = agent.route("Сгенерируй недельный статус")
    assert res.tool == "generate_weekly_status"
    assert "Прогресс" in res.text


def test_route_deterministic_fallback_search():
    with patch.object(agent, "search_docs", return_value=agent.ToolResult(
        tool="search_docs", data={"answer": "ok", "dont_know": False}, text="ok"
    )) as m:
        res = agent.route("Сколько команд в проекте?")
    assert res.tool == "search_docs"
    m.assert_called_once()


def test_generate_weekly_status_requires_three_docs():
    # Retrieval returns only one doc -> graceful degrade, no LLM call.
    fake = MagicMock()
    one_doc = [(DummyDoc("08_status_2026-11-21.md", "1", "x"), 0.9)]
    with patch.object(agent, "retrieve", return_value=one_doc), patch(
        "app.config.get_llm", return_value=fake
    ):
        resp = agent.generate_weekly_status()
    assert len({s.doc_id for s in resp.sources}) < 3
    assert "нет данных в документах" in resp.report_md
    fake.invoke.assert_not_called()
