"""Tests for the vector-index facade and both backends (ТЗ §2.9)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.index import get_index, reset_index
from app.index.clickhouse_backend import ClickHouseIndex, IndexUnavailable
from app.index.faiss_backend import FaissIndex


@pytest.fixture(autouse=True)
def _reset():
    reset_index()
    yield
    reset_index()


def test_factory_returns_faiss_by_default():
    index = get_index()
    assert isinstance(index, FaissIndex)
    assert index.name == "faiss"


def test_factory_returns_clickhouse_when_configured(monkeypatch):
    monkeypatch.setenv("INDEX_BACKEND", "clickhouse")
    monkeypatch.setenv("CLICKHOUSE_URL", "http://ch.local:8123")
    monkeypatch.setenv("CLICKHOUSE_DATABASE", "rag")
    monkeypatch.setenv("CLICKHOUSE_TABLE", "chunks")
    from app.config import get_settings

    get_settings.cache_clear()
    reset_index()
    try:
        index = get_index()
        assert isinstance(index, ClickHouseIndex)
        assert index.url == "http://ch.local:8123"
        assert (index.database, index.table) == ("rag", "chunks")
    finally:
        get_settings.cache_clear()


def test_factory_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("INDEX_BACKEND", "elastic")
    from app.config import get_settings

    get_settings.cache_clear()
    reset_index()
    try:
        with pytest.raises(ValueError):
            get_index()
    finally:
        get_settings.cache_clear()


def test_faiss_build_and_search_roundtrip(tmp_path):
    index = FaissIndex(tmp_path / "idx")
    assert index.is_ready() is False

    texts = [
        "passage: реестр открытых рисков R-01 задержка интеграции с вендором",
        "passage: SLA вендора по latency p95 250 мс",
        "passage: дорожная карта и вехи проекта",
    ]
    metadatas = [
        {"doc_id": "03_risks.md", "section": "Реестр открытых рисков",
         "chunk_id": "c1", "raw_text": texts[0]},
        {"doc_id": "09_vendor_poc.md", "section": "SLA",
         "chunk_id": "c2", "raw_text": texts[1]},
        {"doc_id": "02_roadmap.md", "section": "Вехи",
         "chunk_id": "c3", "raw_text": texts[2]},
    ]

    assert index.build(texts, metadatas) == 3
    assert index.is_ready() is True

    results = index.search("какой SLA у вендора?", k=2)
    assert len(results) == 2
    doc, score = results[0]
    assert doc.metadata["doc_id"] == "09_vendor_poc.md"
    assert 0.0 <= score <= 1.0
    assert results[0][1] >= results[1][1]

    filtered = index.search("риски", k=3, metadata_filter={"doc_id": "03_risks.md"})
    assert all(doc.metadata["doc_id"] == "03_risks.md" for doc, _ in filtered)


def test_faiss_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FaissIndex(tmp_path / "absent").search("вопрос", k=3)


def test_clickhouse_search_sql_has_vector_search_and_filters():
    index = ClickHouseIndex(url="http://localhost:8123", database="rag", table="chunks")
    sql = index.search_sql(4)
    assert "cosineDistance(embedding" in sql
    assert "ORDER BY distance ASC LIMIT 4" in sql
    assert "`rag`.`chunks`" in sql

    filtered = index.search_sql(2, {"doc_id": "03_risks.md", "unknown": "x", "section": ""})
    assert "WHERE doc_id = '03_risks.md'" in filtered
    assert "unknown" not in filtered


def test_clickhouse_sql_escapes_quotes():
    index = ClickHouseIndex()
    sql = index.search_sql(1, {"section": "O'Brien"})
    assert "O\\'Brien" in sql


def test_clickhouse_is_ready_false_when_server_is_down(monkeypatch):
    import requests

    def boom(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("app.index.clickhouse_backend.requests.post", boom)
    index = ClickHouseIndex()
    assert index.is_ready() is False


def test_clickhouse_search_parses_rows(monkeypatch):
    payload = json.dumps(
        {"doc_id": "03_risks.md", "section": "Реестр открытых рисков", "date": "2026-11-21",
         "version": "1.4", "chunk_id": "c1", "raw_text": "R-01", "distance": 0.12}
    )
    captured: dict = {}

    def fake_post(url, params=None, data=None, timeout=None):
        captured["query"] = params["query"]
        captured["embedding_param"] = params["param_embedding"]
        captured["body"] = data
        return SimpleNamespace(status_code=200, text=payload + "\n")

    monkeypatch.setattr("app.index.clickhouse_backend.requests.post", fake_post)
    monkeypatch.setattr(
        "app.index.clickhouse_backend.get_embeddings",
        lambda: SimpleNamespace(embed_query=lambda text: [0.1, 0.2, 0.3]),
    )

    index = ClickHouseIndex()
    results = index.search("какие риски?", k=1)

    assert len(results) == 1
    doc, score = results[0]
    assert doc.metadata["doc_id"] == "03_risks.md"
    assert doc.page_content == "R-01"
    assert score == pytest.approx(0.88)
    assert json.loads(captured["embedding_param"]) == [0.1, 0.2, 0.3]
    assert captured["body"] is None


def test_clickhouse_http_error_raises_unavailable(monkeypatch):
    monkeypatch.setattr(
        "app.index.clickhouse_backend.requests.post",
        lambda *a, **k: SimpleNamespace(status_code=500, text="boom"),
    )
    with pytest.raises(IndexUnavailable):
        ClickHouseIndex()._execute("SELECT 1")

    # is_ready() must swallow it and report "not ready" instead
    assert ClickHouseIndex().is_ready() is False


def test_rag_retrieve_goes_through_the_facade(monkeypatch):
    from app import rag

    fake_doc = SimpleNamespace(
        page_content="text",
        metadata={"doc_id": "09_vendor_poc.md", "section": "SLA", "raw_text": "text"},
    )

    class FakeIndex:
        name = "fake"

        def is_ready(self):
            return True

        def search(self, question, k, metadata_filter=None):
            assert question == "SLA?"
            assert k == 3
            return [(fake_doc, 0.77)]

        def build(self, texts, metadatas):  # pragma: no cover
            return 0

    monkeypatch.setattr("app.index.get_index", lambda: FakeIndex())

    results = rag.retrieve("SLA?", top_k=3)
    assert results == [(fake_doc, 0.77)]
    assert rag.is_index_ready() is True


def test_rag_is_index_ready_false_when_backend_raises(monkeypatch):
    from app import rag

    class Broken:
        name = "broken"

        def is_ready(self):
            raise IndexUnavailable("down")

    monkeypatch.setattr("app.index.get_index", lambda: Broken())
    assert rag.is_index_ready() is False
