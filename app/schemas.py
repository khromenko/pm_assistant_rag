"""Pydantic schemas for API requests/responses."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Source(BaseModel):
    """A single cited source fragment."""

    doc_id: str = Field(description="Document id, e.g. '03_risks.md'")
    section: str = Field(default="", description="Section within the document")
    date: str = Field(default="", description="Document date (ISO), if known")
    version: str = Field(default="", description="Document version, if known")
    score: float = Field(default=0.0, description="Relevance score from retriever")
    snippet: str = Field(default="", description="Short text fragment used as evidence")


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="User question in Russian (soft limit from config is 1000 chars)",
    )
    top_k: int | None = Field(default=None, description="Override number of retrieved chunks")
    use_agent: bool = Field(
        default=False,
        description="If True, route the question through the agent tools (risks/deps/status).",
    )


class AskResponse(BaseModel):
    answer: str = Field(description="Answer grounded in documents with citations")
    sources: list[Source] = Field(default_factory=list)
    dont_know: bool = Field(default=False, description="True if answer not found in docs")
    latency_ms: int = Field(default=0, description="End-to-end latency in milliseconds")
    tool: str | None = Field(default=None, description="Agent tool used, if any")
    request_id: str = Field(default="", description="Trace id, also returned in X-Request-ID")


class WeeklyStatusRequest(BaseModel):
    """Request for weekly status generation."""

    project: str = Field(default="Project Dfast")
    period: str | None = Field(
        default=None,
        description="Period label, e.g. '2026-11-15..2026-11-21'. If None, latest available.",
    )


class WeeklyStatusResponse(BaseModel):
    report_md: str = Field(description="Structured weekly status in Markdown with citations")
    sources: list[Source] = Field(default_factory=list)
    latency_ms: int = Field(default=0)
    request_id: str = Field(default="", description="Trace id, also returned in X-Request-ID")


class HealthResponse(BaseModel):
    status: str = "ok"
    index_ready: bool = False
    provider: str = ""
