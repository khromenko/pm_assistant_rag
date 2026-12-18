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


def _api_log_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "rag-assistant.api"]


def test_ask_is_visible_in_application_log(monkeypatch, caplog):
    from app.schemas import AskResponse

    caplog.set_level("INFO", logger="rag-assistant.api")

    def fake_answer(question, top_k=None, metadata_filter=None, request_id=None):
        return AskResponse(
            answer="Ответ [03_risks.md, Реестр]", sources=[], dont_know=False,
            latency_ms=42, request_id=request_id or "rid",
        )

    monkeypatch.setattr("app.main.answer_question", fake_answer)
    r = client.post("/ask", json={"question": "Какие открытые риски?"})

    lines = _api_log_lines(caplog)
    request_id = r.headers["X-Request-ID"]
    assert any("API /ask" in line and f"rid={request_id}" in line for line in lines)
    assert any("question=" in line and "Какие открытые риски?" in line for line in lines)
    assert any(
        f"rid={request_id}" in line and "latency=42ms" in line and "mode=rag" in line
        for line in lines
    )


def test_ask_log_masks_pii_in_question(monkeypatch, caplog):
    from app.schemas import AskResponse

    caplog.set_level("INFO", logger="rag-assistant.api")
    monkeypatch.setattr(
        "app.main.answer_question",
        lambda question, top_k=None, metadata_filter=None, request_id=None: AskResponse(
            answer="ok", request_id=request_id or "rid"
        ),
    )
    client.post("/ask", json={"question": "Написать на ivan@example.com?"})

    joined = " ".join(_api_log_lines(caplog))
    assert "ivan@example.com" not in joined
    assert "[REDACTED:email]" in joined


def test_ask_error_is_logged_with_status(monkeypatch, caplog):
    from app import main

    caplog.set_level("INFO", logger="rag-assistant.api")

    def boom(question, top_k=None, metadata_filter=None, request_id=None):
        raise RuntimeError("LLM call failed: timeout")

    monkeypatch.setattr("app.main.answer_question", boom)
    r = client.post("/ask", json={"question": "Какие риски?"})

    assert r.status_code == 502
    assert any("error=502" in line and "timeout" in line for line in _api_log_lines(caplog))


def test_weekly_status_is_logged(monkeypatch, caplog):
    from app.schemas import WeeklyStatusResponse

    caplog.set_level("INFO", logger="rag-assistant.api")

    def fake_status(project="Project Dfast", period=None, request_id=None):
        return WeeklyStatusResponse(
            report_md="# Статус", sources=[], latency_ms=1234,
            request_id=request_id or "rid",
        )

    monkeypatch.setattr("app.agent.generate_weekly_status", fake_status)
    r = client.post("/weekly_status", json={"project": "Project Dfast"})

    request_id = r.headers["X-Request-ID"]
    lines = _api_log_lines(caplog)
    assert any("API /weekly_status" in line and f"rid={request_id}" in line for line in lines)
    assert any("latency=1234ms" in line and "chars=8" in line for line in lines)


def test_health_does_not_add_application_log_lines(caplog):
    caplog.set_level("INFO", logger="rag-assistant.api")
    client.get("/health")
    assert _api_log_lines(caplog) == []


def test_api_client_logs_outgoing_call(caplog, monkeypatch):
    from app import api_client

    caplog.set_level("INFO", logger="rag-assistant.api_client")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"answer": "ok", "request_id": "rid-from-api"}

    monkeypatch.setattr(api_client.requests, "post", lambda *a, **k: FakeResponse())
    api_client.ask("Какие риски?")

    lines = [r.getMessage() for r in caplog.records if r.name == "rag-assistant.api_client"]
    assert any("POST /ask" in line and "rid=rid-from-api" in line for line in lines)
