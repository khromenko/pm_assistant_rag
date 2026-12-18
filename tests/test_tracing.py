"""Tests for the tracing facade and backends (ТЗ §2.1, DoD п.1–2)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import tracing
from app.tracing import build_event, get_tracer, reset_tracer, usage_tokens
from app.tracing.backends import (
    ConsoleTracer,
    JsonlTracer,
    LangfuseTracer,
    MultiTracer,
    NullTracer,
    format_console_line,
)

REQUIRED_KEYS = {
    "request_id",
    "ts",
    "question",
    "route",
    "retrieval",
    "prompt_version",
    "config_hash",
    "model",
    "answer",
    "citations",
    "don_t_know",
    "latency_ms",
    "tokens",
    "cost_rub",
    "status",
}


def _event(**kwargs):
    defaults = {"question": "Какие открытые риски?", "route": "search_docs"}
    defaults.update(kwargs)
    return build_event(**defaults)


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def trace_session():
    """Private logger for console assertions so caplog does not see app-wide lines."""
    import logging

    return logging.getLogger(f"test.trace.{id(object())}")


def test_jsonl_tracer_writes_one_line_per_event(tmp_path):
    tracer = JsonlTracer(tmp_path / "traces" / "traces.jsonl")
    tracer.emit(_event(answer="R-01, владелец Дмитрий [03_risks.md, Реестр]"))
    tracer.emit(_event(question="Второй вопрос"))

    rows = _read_lines(tmp_path / "traces" / "traces.jsonl")
    assert len(rows) == 2
    assert REQUIRED_KEYS <= set(rows[0])
    assert rows[0]["route"] == "search_docs"
    assert rows[0]["answer"].startswith("R-01")


def test_trace_contains_no_document_body(tmp_path):
    from app.tracing import RetrievalHit

    tracer = JsonlTracer(tmp_path / "traces.jsonl")
    tracer.emit(
        _event(
            answer="Ответ [03_risks.md, Реестр открытых рисков]",
            retrieval=[
                RetrievalHit(
                    doc_id="03_risks.md",
                    section="Реестр открытых рисков",
                    score=0.83,
                    chunk_id="03_risks.md::Реестр открытых рисков::0",
                )
            ],
        )
    )
    raw = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert "raw_text" not in raw
    assert "| R-01 |" not in raw  # no markdown table rows from the corpus
    hit = json.loads(raw.splitlines()[0])["retrieval"][0]
    assert hit["doc_id"] == "03_risks.md"
    assert hit["score"] == 0.83


def test_trace_masks_question_and_answer(tmp_path):
    tracer = JsonlTracer(tmp_path / "traces.jsonl")
    tracer.emit(
        _event(
            question="Что писать на ivan@example.com?",
            answer="Пишите на ivan@example.com, телефон +7 999 123-45-67",
        )
    )
    raw = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert "ivan@example.com" not in raw
    assert "999 123-45-67" not in raw
    assert "[REDACTED:email]" in raw


def test_event_is_annotated_with_prompt_version_and_config_hash():
    event = _event()
    assert event.prompt_version == "v3"
    assert len(event.config_hash) == 64
    assert event.model is not None and event.model.provider
    assert event.latency_ms.total == 0


def test_error_event_keeps_status_and_error():
    event = _event(status="error", error="LLM call failed: timeout")
    assert event.status == "error"
    assert "timeout" in (event.error or "")


def test_request_ids_are_unique():
    first, second = _event(), _event()
    assert first.request_id != second.request_id


def test_usage_tokens_from_usage_metadata_and_fallback():
    meta_msg = SimpleNamespace(
        usage_metadata={"input_tokens": 1850, "output_tokens": 240}, response_metadata={}
    )
    assert usage_tokens(meta_msg) == (1850, 240)

    fallback = SimpleNamespace(
        usage_metadata=None, response_metadata={"token_usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    )
    assert usage_tokens(fallback) == (10, 5)

    assert usage_tokens(SimpleNamespace(usage_metadata=None, response_metadata={})) == (0, 0)


def test_multi_tracer_survives_failing_backend(tmp_path):
    class Broken:
        def emit(self, event):
            raise RuntimeError("backend down")

    path = tmp_path / "traces.jsonl"
    MultiTracer([Broken(), JsonlTracer(path)]).emit(_event())

    assert len(_read_lines(path)) == 1


def test_langfuse_tracer_uses_injected_client():
    calls = {}

    class FakeClient:
        def trace(self, **kwargs):
            calls.update(kwargs)

    tracer = LangfuseTracer(client=FakeClient())
    tracer.emit(_event(request_id="abc123", answer="ok"))

    assert calls["id"] == "abc123"
    assert calls["metadata"]["model"]["provider"]
    assert calls["metadata"]["status"] == "ok"


def test_langfuse_tracer_never_raises_when_service_is_down():
    class BrokenClient:
        def trace(self, **kwargs):
            raise ConnectionError("langfuse unreachable")

    LangfuseTracer(client=BrokenClient()).emit(_event())  # must not raise


def test_null_and_factory_backends(tmp_path, monkeypatch):
    assert isinstance(get_tracer(), NullTracer)  # conftest sets TRACE_BACKEND=null
    assert JsonlTracer(tmp_path / "x.jsonl") is not None

    monkeypatch.setenv("TRACE_BACKEND", "jsonl")
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "factory.jsonl"))
    monkeypatch.setenv("TRACE_CONSOLE", "false")  # без консольной надстройки — чистый JsonlTracer
    from app.config import get_settings

    get_settings.cache_clear()
    reset_tracer()

    tracer = get_tracer()
    assert isinstance(tracer, JsonlTracer)
    tracing.emit(_event())
    assert (tmp_path / "factory.jsonl").exists()


def test_unknown_backend_is_reported(monkeypatch):
    monkeypatch.setenv("TRACE_BACKEND", "kafka")
    from app.config import get_settings

    get_settings.cache_clear()
    reset_tracer()

    with pytest.raises(ValueError):
        get_tracer()


def test_console_tracer_logs_one_line_with_key_fields(monkeypatch):
    import logging

    session = trace_session()
    from app.tracing.backends import ConsoleTracer

    captured: list[logging.LogRecord] = []

    class Collector(logging.Handler):
        def emit(self, record):  # noqa: D401
            captured.append(record)

    target = logging.getLogger(session.name)
    target.setLevel(logging.DEBUG)
    handler = Collector()
    target.addHandler(handler)
    monkeypatch.setattr(target, "propagate", False)
    try:
        ConsoleTracer(session.name).emit(
            _event(request_id="rid-1", retrieval_ms=25, llm_ms=1900)
        )
    finally:
        target.removeHandler(handler)

    assert len(captured) == 1
    record = captured[0]
    message = record.getMessage()
    assert record.levelname == "INFO"
    assert "rid=rid-1" in message
    assert "route=search_docs" in message
    assert "total=1925ms" in message


def test_console_line_for_error_is_warning_and_has_error_text(monkeypatch):
    import logging

    session = trace_session()
    from app.tracing.backends import ConsoleTracer

    captured: list[logging.LogRecord] = []

    class Collector(logging.Handler):
        def emit(self, record):
            captured.append(record)

    target = logging.getLogger(session.name)
    target.setLevel(logging.DEBUG)
    handler = Collector()
    target.addHandler(handler)
    monkeypatch.setattr(target, "propagate", False)
    try:
        ConsoleTracer(session.name).emit(
            _event(status="error", error="LLM call failed: timeout", request_id="rid-err")
        )
    finally:
        target.removeHandler(handler)

    assert len(captured) == 1
    assert captured[0].levelname == "WARNING"
    assert "status=error" in captured[0].getMessage()
    assert "timeout" in captured[0].getMessage()


def test_console_line_carries_no_document_text_or_pii():
    from app.tracing import RetrievalHit

    event = _event(
        question="Письмо ivan@example.com про риски",
        answer="Ответ на ivan@example.com [03_risks.md, Реестр открытых рисков]",
        retrieval=[RetrievalHit(doc_id="03_risks.md", section="Реестр", score=0.9)],
        citations=["[03_risks.md, Реестр открытых рисков]"],
    )
    line = format_console_line(event)
    assert "ivan@example.com" not in line  # маскировка уже применена в событии
    assert "Ответ" not in line  # тела ответа в консоли нет, только счётчики
    assert "03_risks.md/Реестр" in line
    assert "citations=1" in line


def test_console_is_added_on_top_of_selected_backend(tmp_path, monkeypatch):
    from app.config import get_settings

    path = tmp_path / "traces.jsonl"
    monkeypatch.setenv("TRACE_BACKEND", "jsonl")
    monkeypatch.setenv("TRACE_PATH", str(path))
    monkeypatch.setenv("TRACE_CONSOLE", "true")
    get_settings.cache_clear()
    reset_tracer()

    tracer = get_tracer()
    assert isinstance(tracer, MultiTracer)
    assert {type(t) for t in tracer._tracers} == {JsonlTracer, ConsoleTracer}

    tracing.emit(_event(request_id="rid-both"))
    assert _read_lines(path)[0]["request_id"] == "rid-both"  # jsonl не сломан


def test_console_can_be_switched_off_and_null_stays_null(tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("TRACE_BACKEND", "jsonl")
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "traces.jsonl"))
    monkeypatch.setenv("TRACE_CONSOLE", "false")
    get_settings.cache_clear()
    reset_tracer()
    assert isinstance(get_tracer(), JsonlTracer)

    monkeypatch.setenv("TRACE_BACKEND", "null")
    monkeypatch.setenv("TRACE_CONSOLE", "true")
    get_settings.cache_clear()
    reset_tracer()
    assert isinstance(get_tracer(), NullTracer)  # null не обрастает консолью


def _use_jsonl(tmp_path, monkeypatch):
    from app.config import get_settings

    path = tmp_path / "traces.jsonl"
    monkeypatch.setenv("TRACE_BACKEND", "jsonl")
    monkeypatch.setenv("TRACE_PATH", str(path))
    get_settings.cache_clear()
    reset_tracer()
    return path


def _dummy_doc():
    return SimpleNamespace(
        page_content="R-01: задержка интеграции",
        metadata={
            "doc_id": "03_risks.md",
            "section": "Реестр открытых рисков",
            "chunk_id": "03_risks.md::Реестр открытых рисков::0",
            "raw_text": "R-01: задержка интеграции",
        },
    )


def test_answer_question_emits_full_trace(tmp_path, monkeypatch):
    path = _use_jsonl(tmp_path, monkeypatch)
    from unittest.mock import MagicMock

    from app import rag

    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: [(_dummy_doc(), 0.9)])
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(
        content="R-01 [03_risks.md, Реестр открытых рисков]",
        usage_metadata={"input_tokens": 100, "output_tokens": 20},
    )
    monkeypatch.setattr("app.config.get_llm", lambda provider=None: llm)

    resp = rag.answer_question("Какие риски?", request_id="rid-1")

    [row] = _read_lines(path)
    assert resp.request_id == "rid-1"
    assert row["request_id"] == "rid-1"
    assert row["route"] == "search_docs"
    assert row["citations"] == ["[03_risks.md, Реестр открытых рисков]"]
    assert row["tokens"] == {"prompt": 100, "completion": 20}
    assert row["retrieval"][0]["chunk_id"].startswith("03_risks.md::")
    assert row["latency_ms"]["llm"] >= 0


def test_llm_failure_emits_error_trace(tmp_path, monkeypatch):
    path = _use_jsonl(tmp_path, monkeypatch)
    from unittest.mock import MagicMock

    from app import rag

    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: [(_dummy_doc(), 0.9)])
    llm = MagicMock()
    llm.invoke.side_effect = TimeoutError("provider timeout")
    monkeypatch.setattr("app.config.get_llm", lambda provider=None: llm)

    with pytest.raises(RuntimeError):
        rag.answer_question("Какие риски?", request_id="rid-err")

    [row] = _read_lines(path)
    assert row["status"] == "error"
    assert "timeout" in row["error"]
    assert row["request_id"] == "rid-err"

