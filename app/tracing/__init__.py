"""Tracing facade: pick a backend from config, emit masked events (ТЗ §2.1).

Usage from the pipeline::

    from app.tracing import build_event, emit

    event = build_event(question=q, route="search_docs", answer=a, ...)
    emit(event)

``TRACE_BACKEND`` (config.yaml ``traces.backend`` / env) selects the backend:
``jsonl`` (default) | ``langfuse`` | ``both`` | ``null``.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from app.config import get_settings
from app.tracing.backends import (
    ConsoleTracer,
    JsonlTracer,
    LangfuseTracer,
    MultiTracer,
    NullTracer,
    Tracer,
    format_console_line,
)
from app.tracing.events import (
    LatencyMs,
    ModelInfo,
    RetrievalHit,
    Stopwatch,
    Tokens,
    TraceEvent,
    build_event,
    new_request_id,
    usage_tokens,
    utc_now_iso,
)

logger = logging.getLogger("rag-assistant.tracing")

__all__ = [
    "ConsoleTracer",
    "LatencyMs",
    "ModelInfo",
    "RetrievalHit",
    "Stopwatch",
    "Tokens",
    "TraceEvent",
    "build_event",
    "emit",
    "format_console_line",
    "get_tracer",
    "new_request_id",
    "reset_tracer",
    "usage_tokens",
    "utc_now_iso",
]


@lru_cache(maxsize=8)
def _build_tracer(backend: str, path: str, console: bool = False) -> Tracer:
    backend = backend.strip().lower()
    tracer: Tracer
    if backend == "null":
        tracer = NullTracer()
    elif backend == "jsonl":
        tracer = JsonlTracer(path)
    elif backend == "langfuse":
        tracer = LangfuseTracer()
    elif backend == "both":
        settings = get_settings()
        tracer = MultiTracer([JsonlTracer(path), LangfuseTracer(
            host=settings.langfuse_host,
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
        )])
    else:
        raise ValueError(
            f"Unknown TRACE_BACKEND={backend!r}; expected jsonl | langfuse | both | null"
        )
    # Дубль в лог приложения: видно активность в `docker logs`/консоли,
    # не открывая jsonl. Не отдельный бэкенд — надстройка над выбранным.
    if console and not isinstance(tracer, NullTracer):
        return MultiTracer([tracer, ConsoleTracer()])
    return tracer


def get_tracer() -> Tracer:
    settings = get_settings()
    return _build_tracer(
        settings.trace_backend, str(settings.trace_path), bool(settings.trace_console)
    )


def reset_tracer() -> None:
    _build_tracer.cache_clear()


def emit(event: TraceEvent) -> None:
    """Emit a trace; observability failures never propagate to the request."""
    try:
        get_tracer().emit(event)
    except Exception as exc:  # noqa: BLE001
        logger.warning("trace emit failed: %s", exc)
