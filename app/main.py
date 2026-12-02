"""FastAPI application: /ask, /weekly_status, /health."""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.rag import answer_question, is_index_ready
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    WeeklyStatusRequest,
    WeeklyStatusResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-assistant")

app = FastAPI(
    title="RAG Project Assistant",
    description="Ассистент руководителя проекта по проектной документации (синтетика).",
    version="0.1.0",
)


@app.get("/")
def root() -> dict:
    """Landing info; the interactive API docs are at /docs."""
    return {
        "name": "RAG Project Assistant",
        "endpoints": ["/health", "/ask", "/weekly_status", "/docs"],
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        index_ready=is_index_ready(),
        provider=settings.llm_provider,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        if req.use_agent:
            from app.agent import route

            result = route(req.question)
            low = result.text.lower()
            dont_know = "нет ответа" in low or "нет данных в документах" in low
            return AskResponse(
                answer=result.text,
                sources=result.sources,
                dont_know=dont_know,
                latency_ms=0,
                tool=result.tool,
            )
        return answer_question(req.question, top_k=req.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/weekly_status", response_model=WeeklyStatusResponse)
def weekly_status(req: WeeklyStatusRequest) -> WeeklyStatusResponse:
    # Implemented in agent stage; imported lazily to avoid hard dependency.
    try:
        from app.agent import generate_weekly_status

        return generate_weekly_status(project=req.project, period=req.period)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
