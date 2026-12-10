"""FastAPI application: /ask, /weekly_status, /health.

Every request gets a trace id, returned in the ``X-Request-ID`` header, so an
incident can be replayed from ``data/traces/traces.jsonl`` (ТЗ §2.1).
"""
from __future__ import annotations

import logging
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response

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
    version="0.2.0",
)


def _new_request_id(response: Response) -> str:
    request_id = uuid4().hex
    response.headers["X-Request-ID"] = request_id
    return request_id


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
def ask(req: AskRequest, response: Response) -> AskResponse:
    request_id = _new_request_id(response)
    try:
        if req.use_agent:
            from app.agent import route

            start = time.perf_counter()
            result = route(req.question, request_id=request_id)
            latency = int((time.perf_counter() - start) * 1000)
            low = result.text.lower()
            dont_know = "нет ответа" in low or "нет данных в документах" in low
            return AskResponse(
                answer=result.text,
                sources=result.sources,
                dont_know=dont_know,
                latency_ms=latency,
                tool=result.tool,
                request_id=request_id,
            )
        return answer_question(req.question, top_k=req.top_k, request_id=request_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc


@app.post("/weekly_status", response_model=WeeklyStatusResponse)
def weekly_status(req: WeeklyStatusRequest, response: Response) -> WeeklyStatusResponse:
    # Implemented in agent stage; imported lazily to avoid hard dependency.
    request_id = _new_request_id(response)
    try:
        from app.agent import generate_weekly_status

        return generate_weekly_status(
            project=req.project, period=req.period, request_id=request_id
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc
