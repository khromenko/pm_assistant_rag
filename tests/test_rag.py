"""Tests for RAG pipeline with mocked LLM (no network)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app import rag
from app.prompts import DONT_KNOW


@pytest.fixture(autouse=True)
def _clear_caches():
    """Ensure cached settings/embeddings/store reset between tests."""
    rag.get_vectorstore.cache_clear()
    rag.get_embeddings.cache_clear()
    yield
    rag.get_vectorstore.cache_clear()
    rag.get_embeddings.cache_clear()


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


def _fake_scored(text="текст про риски R-01", score=0.8):
    return [(DummyDoc("03_risks.md", "Реестр рисков", text), score)]


def test_answer_returns_sources_and_llm_content():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(
        content="R-01 владелец Дмитрий [03_risks.md, Реестр открытых рисков]"
    )
    with patch.object(rag, "retrieve", return_value=_fake_scored()), patch(
        "app.config.get_llm", return_value=llm
    ):
        resp = rag.answer_question("Какие риски?")
    assert resp.dont_know is False
    assert "R-01" in resp.answer
    assert resp.sources and resp.sources[0].doc_id == "03_risks.md"
    assert resp.latency_ms >= 0


def test_answer_without_valid_citation_is_replaced_by_refusal():
    """Guardrail §2.4: an answer with no citation that exists in the corpus is refused."""
    from app.guardrails import CONFIRMATION_FAILED

    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="Пилот запущен 17 ноября, всё хорошо.")
    with patch.object(rag, "retrieve", return_value=_fake_scored()), patch(
        "app.config.get_llm", return_value=llm
    ):
        resp = rag.answer_question("Когда запущен пилот?")
    assert resp.dont_know is True
    assert resp.answer == CONFIRMATION_FAILED


def test_answer_dont_know_when_below_min_score():
    llm = MagicMock()
    with patch.object(rag, "retrieve", return_value=_fake_scored(score=0.01)), patch(
        "app.config.get_llm", return_value=llm
    ):
        resp = rag.answer_question("Что-то вне домена")
    assert resp.dont_know is True
    assert resp.answer == DONT_KNOW
    llm.invoke.assert_not_called()


def test_answer_dont_know_when_model_says_so():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=DONT_KNOW)
    with patch.object(rag, "retrieve", return_value=_fake_scored()), patch(
        "app.config.get_llm", return_value=llm
    ):
        resp = rag.answer_question("Какой бюджет?")
    assert resp.dont_know is True


def test_answer_raises_on_empty_retrieval():
    with patch.object(rag, "retrieve", return_value=[]):
        resp = rag.answer_question("вопрос")
    assert resp.dont_know is True
    assert resp.answer == DONT_KNOW


def test_long_report_with_mid_text_gap_is_not_a_refusal():
    """q16-регресс: фраза «в документах нет…» в середине отчёта не делает ответ отказом."""
    from app.rag import _llm_says_dont_know

    report = (
        "**Контакт вендора** — Эльвира Дан [01_project_charter.md, Внешний вендор]. "
        "**Результаты PoC** — p95 210 мс [09_vendor_poc.md, Результаты PoC]. "
        "**Открытые вопросы** — формат ключей; в документах нет сроков лицензии."
    )
    assert _llm_says_dont_know(report) is False


def test_refusal_at_answer_start_is_detected_even_with_citations():
    from app.rag import _llm_says_dont_know

    refusal = (
        "В документах нет ответа на этот вопрос. "
        "В предоставленных фрагментах нет оценки влияния [03_risks.md, Примечание о приоритетах]."
    )
    assert _llm_says_dont_know(refusal) is True


def test_llm_says_dont_know_markers():
    assert rag._llm_says_dont_know("В документах нет ответа на этот вопрос") is True
    assert rag._llm_says_dont_know("нет данных в документах") is True
    assert rag._llm_says_dont_know("Пилот запущен [08, x]") is False
