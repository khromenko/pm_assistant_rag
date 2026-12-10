"""Trace backends behind one interface (ТЗ §2.1: JSONL local | Langfuse).

Default backend is the local JSONL file: no external services, one JSON object
per request, ``grep`` over it answers most incident questions. The Langfuse
backend is an alternative implementation of the same interface; it must never
break a request when the service or the client library is unavailable.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Protocol

from app.tracing.events import TraceEvent

logger = logging.getLogger("rag-assistant.tracing")


class Tracer(Protocol):
    def emit(self, event: TraceEvent) -> None: ...


class NullTracer:
    """Disables tracing explicitly (``TRACE_BACKEND=null``)."""

    def emit(self, event: TraceEvent) -> None:
        return None


class JsonlTracer:
    """Append-only JSONL file, thread-safe (FastAPI runs sync handlers in a pool)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def emit(self, event: TraceEvent) -> None:
        line = event.model_dump_json()
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class LangfuseTracer:
    """Sends the same event to a Langfuse instance (self-hosted or cloud).

    The client is injected in tests. In production it is imported lazily so the
    package stays optional: if ``langfuse`` is not installed or the service is
    down, the tracer logs a warning once and becomes a no-op.
    """

    def __init__(
        self,
        host: str | None = None,
        public_key: str | None = None,
        secret_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._client = client
        self._warned = False
        if self._client is None:
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]
            except ImportError:
                self._warn("langfuse package is not installed; traces go to JSONL only")
            else:
                try:
                    self._client = Langfuse(
                        host=host, public_key=public_key, secret_key=secret_key
                    )
                except Exception as exc:  # noqa: BLE001 - never break a request
                    self._warn(f"langfuse client init failed: {exc}")

    def _warn(self, message: str) -> None:
        if not self._warned:
            logger.warning(message)
            self._warned = True

    def emit(self, event: TraceEvent) -> None:
        if self._client is None:
            return
        try:
            self._client.trace(
                id=event.request_id,
                name=event.route,
                input=event.question,
                output=event.answer,
                metadata={
                    "prompt_version": event.prompt_version,
                    "config_hash": event.config_hash,
                    "model": event.model.model_dump() if event.model else None,
                    "retrieval": [hit.model_dump() for hit in event.retrieval],
                    "don_t_know": event.don_t_know,
                    "latency_ms": event.latency_ms.model_dump(),
                    "tokens": event.tokens.model_dump(),
                    "cost_rub": event.cost_rub,
                    "status": event.status,
                    "error": event.error,
                    "guardrails": event.guardrails,
                },
            )
        except Exception as exc:  # noqa: BLE001 - observability must not fail requests
            self._warn(f"langfuse emit failed: {exc}")


class MultiTracer:
    """Fan-out (``TRACE_BACKEND=both``): one failing backend never hides the others."""

    def __init__(self, tracers: list[Tracer]) -> None:
        self._tracers = tracers

    def emit(self, event: TraceEvent) -> None:
        for tracer in self._tracers:
            try:
                tracer.emit(event)
            except Exception as exc:  # noqa: BLE001
                logger.warning("trace backend %s failed: %s", type(tracer).__name__, exc)
