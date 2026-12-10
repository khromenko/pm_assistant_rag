"""Smoke tests for FastAPI endpoints (LLM mocked)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import rag
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "index_ready" in body


def test_ask_returns_answer(monkeypatch):
    from app.schemas import AskResponse, Source

    def fake_answer(question, top_k=None, metadata_filter=None, request_id=None):
        return AskResponse(
            answer="Ответ [03_risks.md, Реестр]",
            sources=[Source(doc_id="03_risks.md", section="Реестр", score=0.9)],
            dont_know=False,
            latency_ms=5,
            request_id=request_id or "test-request",
        )

    monkeypatch.setattr("app.main.answer_question", fake_answer)
    r = client.post("/ask", json={"question": "Какие риски?"})
    assert r.status_code == 200
    body = r.json()
    assert body["dont_know"] is False
    assert body["sources"][0]["doc_id"] == "03_risks.md"
    assert body["request_id"] == r.headers["X-Request-ID"]


def test_ask_validation_empty_question():
    r = client.post("/ask", json={"question": ""})
    assert r.status_code == 422


def test_ask_agent_mode(monkeypatch):
    from app.agent import ToolResult
    from app.schemas import Source

    def fake_route(question, request_id=None):
        return ToolResult(
            tool="get_open_risks",
            data={"risks": []},
            sources=[Source(doc_id="03_risks.md", section="Реестр")],
            text="**Открытые риски** - R-01 [03_risks.md, Реестр]",
        )

    monkeypatch.setattr("app.agent.route", fake_route)
    r = client.post("/ask", json={"question": "Какие риски?", "use_agent": True})
    assert r.status_code == 200
    body = r.json()
    assert body["tool"] == "get_open_risks"
    assert body["dont_know"] is False
    assert body["request_id"] == r.headers["X-Request-ID"]
