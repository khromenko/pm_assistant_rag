"""Trace event schema (ТЗ §2.1) and construction helpers.

One event per request. Document bodies are never part of an event: retrieval is
described by ``doc_id`` / ``section`` / ``score`` / ``chunk_id`` only.
"""
from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.pii import mask_text


class RetrievalHit(BaseModel):
    doc_id: str = ""
    section: str = ""
    score: float = 0.0
    chunk_id: str = ""


class ModelInfo(BaseModel):
    provider: str = ""
    name: str = ""
    temperature: float | None = None


class LatencyMs(BaseModel):
    retrieval: int = 0
    llm: int = 0
    total: int = 0


class Tokens(BaseModel):
    prompt: int = 0
    completion: int = 0


class TraceEvent(BaseModel):
    """A single request trace, matching the schema from the task spec."""

    request_id: str
    ts: str
    question: str
    route: str
    retrieval: list[RetrievalHit] = Field(default_factory=list)
    prompt_version: str = ""
    config_hash: str = ""
    model: ModelInfo | None = None
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    don_t_know: bool = False
    latency_ms: LatencyMs = Field(default_factory=LatencyMs)
    tokens: Tokens = Field(default_factory=Tokens)
    cost_rub: float | None = None
    status: str = "ok"  # ok | error
    error: str | None = None
    guardrails: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


def new_request_id() -> str:
    return uuid.uuid4().hex


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def usage_tokens(message: Any) -> tuple[int, int]:
    """Extract (prompt, completion) tokens from a LangChain AI message.

    LangChain exposes ``usage_metadata`` for providers that report usage
    (DeepSeek/OpenAI do). Fallback: ``response_metadata.token_usage``.
    Anything unavailable returns zeros — cost then stays ``None`` instead of a
    fabricated number.
    """
    meta = getattr(message, "usage_metadata", None) or {}
    if isinstance(meta, dict) and (meta.get("input_tokens") or meta.get("output_tokens")):
        return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    raw = getattr(message, "response_metadata", None) or {}
    if isinstance(raw, dict):
        usage = raw.get("token_usage") or raw.get("usage") or {}
        if isinstance(usage, dict):
            return (
                int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
            )
    return 0, 0


def build_event(
    *,
    question: str,
    route: str,
    answer: str = "",
    retrieval: list[RetrievalHit] | None = None,
    citations: list[str] | None = None,
    don_t_know: bool = False,
    retrieval_ms: int = 0,
    llm_ms: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cost_rub: float | None = None,
    status: str = "ok",
    error: str | None = None,
    request_id: str | None = None,
    prompt_name: str = "answer",
    guardrails: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    model_provider: str | None = None,
    model_name: str | None = None,
) -> TraceEvent:
    """Build a masked, settings-annotated trace event."""
    from app.config import get_settings
    from app.prompt_registry import config_hash, get_prompt

    settings = get_settings()
    try:
        prompt_version = get_prompt(prompt_name).version
    except (FileNotFoundError, KeyError, ValueError):
        prompt_version = ""
    try:
        config_digest = config_hash()
    except (FileNotFoundError, KeyError, ValueError):
        config_digest = ""

    total = retrieval_ms + llm_ms
    if cost_rub is None and (prompt_tokens or completion_tokens):
        from app.cost import cost_rub_or_none

        cost_rub = cost_rub_or_none(
            prompt_tokens, completion_tokens, settings.llm_provider, settings.llm_model
        )

    return TraceEvent(
        request_id=request_id or new_request_id(),
        ts=utc_now_iso(),
        question=mask_text(question),
        route=route,
        retrieval=retrieval or [],
        prompt_version=prompt_version,
        config_hash=config_digest,
        model=ModelInfo(
            provider=model_provider or settings.llm_provider,
            name=model_name or settings.llm_model,
            temperature=settings.llm_temperature,
        ),
        answer=mask_text(answer),
        citations=citations or [],
        don_t_know=don_t_know,
        latency_ms=LatencyMs(retrieval=retrieval_ms, llm=llm_ms, total=total),
        tokens=Tokens(prompt=prompt_tokens, completion=completion_tokens),
        cost_rub=cost_rub,
        status=status,
        error=mask_text(error) if error else None,
        guardrails=guardrails or [],
        meta=meta or {},
    )


class Stopwatch:
    """Tiny helper for phase timings in milliseconds."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)
