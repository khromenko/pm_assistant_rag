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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("rag-assistant")
api_logger = logging.getLogger("rag-assistant.api")

app = FastAPI(
    title="RAG Project Assistant",
    description="Ассистент руководителя проекта по проектной документации (синтетика).",
    version="0.2.0",
)


def _new_request_id(response: Response) -> str:
    request_id = uuid4().hex
    response.headers["X-Request-ID"] = request_id
    return request_id


def _mask(text: str) -> str:
    """Mask PII before a question reaches the log (same rules as traces)."""
    from app.pii import mask_text

    return mask_text(text)


def _clip(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _log_request(route: str, request_id: str, question: str | None = None) -> None:
    if question is None:
        api_logger.info("API %s rid=%s", route, request_id)
    else:
        api_logger.info(
            "API %s rid=%s question=%r", route, request_id, _clip(_mask(question))
        )


def _log_response(route: str, request_id: str, latency_ms: int, **fields: object) -> None:
    extra = " ".join(f"{key}={value}" for key, value in fields.items())
    api_logger.info(
        "API %s rid=%s latency=%dms %s", route, request_id, latency_ms, extra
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
def ask(req: AskRequest, response: Response) -> AskResponse:
    request_id = _new_request_id(response)
    _log_request("/ask", request_id, req.question)
    start = time.perf_counter()
    try:
        if req.use_agent:
            from app.agent import route

            start = time.perf_counter()
            result = route(req.question, request_id=request_id)
            latency = int((time.perf_counter() - start) * 1000)
            low = result.text.lower()
            dont_know = "нет ответа" in low or "нет данных в документах" in low
            _log_response(
                "/ask", request_id, latency,
                mode="agent", tool=result.tool, dont_know=dont_know,
                sources=len(result.sources),
            )
            return AskResponse(
                answer=result.text,
                sources=result.sources,
                dont_know=dont_know,
                latency_ms=latency,
                tool=result.tool,
                request_id=request_id,
            )
        resp = answer_question(req.question, top_k=req.top_k, request_id=request_id)
        _log_response(
            "/ask", request_id, resp.latency_ms,
            mode="rag", dont_know=resp.dont_know, sources=len(resp.sources),
        )
        return resp
    except FileNotFoundError as exc:
        _log_response("/ask", request_id, _elapsed_ms(start), error=f"503: {exc}")
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc
    except RuntimeError as exc:
        _log_response("/ask", request_id, _elapsed_ms(start), error=f"502: {exc}")
        raise HTTPException(
            status_code=502, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc


@app.post("/weekly_status", response_model=WeeklyStatusResponse)
def weekly_status(req: WeeklyStatusRequest, response: Response) -> WeeklyStatusResponse:
    # Implemented in agent stage; imported lazily to avoid hard dependency.
    request_id = _new_request_id(response)
    _log_request("/weekly_status", request_id)
    start = time.perf_counter()
    try:
        from app.agent import generate_weekly_status

        resp = generate_weekly_status(
            project=req.project, period=req.period, request_id=request_id
        )
        _log_response(
            "/weekly_status", request_id, resp.latency_ms,
            project=req.project, sources=len(resp.sources),
            chars=len(resp.report_md),
        )
        return resp
    except FileNotFoundError as exc:
        _log_response("/weekly_status", request_id, _elapsed_ms(start), error=f"503: {exc}")
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc
    except RuntimeError as exc:
        _log_response("/weekly_status", request_id, _elapsed_ms(start), error=f"502: {exc}")
        raise HTTPException(
            status_code=502, detail=str(exc), headers={"X-Request-ID": request_id}
        ) from exc


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
