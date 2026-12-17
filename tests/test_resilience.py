"""Failure scenarios through the API (ТЗ §2.7: «отказ, а не 500»)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset_index(tmp_path, monkeypatch):
    from app import rag
    from app.config import get_settings
    from app.index import reset_index

    rag.get_vectorstore.cache_clear()
    reset_index()
    yield
    rag.get_vectorstore.cache_clear()
    reset_index()
    get_settings.cache_clear()


def test_empty_index_returns_503_with_request_id(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "empty_index"))
    from app.config import get_settings
    from app.index import reset_index
    from app import rag

    get_settings.cache_clear()
    reset_index()
    rag.get_vectorstore.cache_clear()

    response = client.post("/ask", json={"question": "Какие риски?"})

    assert response.status_code == 503
    assert "индекс" in response.json()["detail"].lower() or "index" in response.json()["detail"].lower()
    assert response.headers.get("X-Request-ID")


def test_all_providers_down_returns_502_not_500(monkeypatch):
    from app import rag

    def fake_retrieve(question, top_k=None, metadata_filter=None):
        from types import SimpleNamespace

        doc = SimpleNamespace(
            page_content="R-01",
            metadata={"doc_id": "03_risks.md", "section": "Реестр открытых рисков", "raw_text": "R-01"},
        )
        return [(doc, 0.9)]

    def down(provider=None):
        raise RuntimeError(f"provider {provider} unreachable")

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    monkeypatch.setattr("app.config.get_llm", down)

    response = client.post("/ask", json={"question": "Какие риски?"})

    assert response.status_code == 502
    assert response.headers.get("X-Request-ID")
    assert "unreachable" in response.json()["detail"]


def test_llm_timeout_returns_502_and_keeps_request_id(monkeypatch):
    from app import rag

    def fake_retrieve(question, top_k=None, metadata_filter=None):
        from types import SimpleNamespace

        doc = SimpleNamespace(
            page_content="R-01",
            metadata={"doc_id": "03_risks.md", "section": "Реестр открытых рисков", "raw_text": "R-01"},
        )
        return [(doc, 0.9)]

    llm = MagicMock()
    llm.invoke.side_effect = TimeoutError("provider timeout")
    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    monkeypatch.setattr("app.config.get_llm", lambda provider=None: llm)

    response = client.post("/ask", json={"question": "Какие риски?"})

    assert response.status_code == 502
    body = response.json()
    assert "timeout" in body["detail"].lower()
    assert response.headers["X-Request-ID"]


def test_health_reports_index_not_ready_for_empty_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "empty"))
    from app.config import get_settings
    from app.index import reset_index

    get_settings.cache_clear()
    reset_index()

    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["index_ready"] is False
