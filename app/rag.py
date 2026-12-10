"""RAG core: retriever + grounded answer with citations + 'don't know' guard.

Responsibilities:
- Load the FAISS index (lazy, cached).
- Retrieve top-k chunks (optionally with a metadata filter).
- Build context with [doc_id, section] markers.
- Call LLM with the grounded prompt.
- Post-check: if no relevant chunks above MIN_SCORE, or the model signals
  "not in documents", return a deterministic "don't know" answer.
"""
from __future__ import annotations

import re
import time
from functools import lru_cache

from app.config import get_settings
from app.guardrails import (
    QUESTION_TOO_LONG,
    build_context as build_grounded_context,
    enforce_citation,
    is_out_of_domain,
    question_too_long,
)
from app.prompts import (
    ANSWER_SYSTEM_PROMPT,
    DONT_KNOW,
    build_answer_user_prompt,
)
from app.schemas import AskResponse, Source
from app.tracing import RetrievalHit, Stopwatch, new_request_id, usage_tokens

E5_QUERY_PREFIX = "query: "

_CITATION_RE = re.compile(r"\[([^\[\],]+),\s*([^\]]+)\]")


@lru_cache
def get_embeddings():
    """Cached embeddings object (shared by index loading and queries)."""
    from app.config import apply_hf_env

    apply_hf_env()
    settings = get_settings()
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache
def get_vectorstore():
    """Load the persisted FAISS index (requires running ingest first)."""
    settings = get_settings()
    index_dir = settings.index_path
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_dir}. Run: uv run python scripts/ingest.py"
        )
    from langchain_community.vectorstores import FAISS

    return FAISS.load_local(
        str(index_dir),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def is_index_ready() -> bool:
    settings = get_settings()
    return (settings.index_path / "index.faiss").exists()


def retrieve(question: str, top_k: int | None = None, metadata_filter: dict | None = None):
    """Return (doc, score) pairs sorted by relevance, scores in [0, 1].

    e5 cosine similarity: we normalize embeddings, so FAISS L2 on unit vectors
    maps to similarity = 1 - distance/2.
    """
    settings = get_settings()
    k = top_k or settings.top_k
    store = get_vectorstore()
    query = E5_QUERY_PREFIX + question

    results = store.similarity_search_with_score(query, k=k, filter=metadata_filter)
    scored = []
    for doc, distance in results:
        similarity = 1.0 - distance / 2.0
        scored.append((doc, similarity))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _to_source(doc, score: float) -> Source:
    md = doc.metadata or {}
    raw = md.get("raw_text", doc.page_content)
    snippet = raw[:280].strip().replace("\n", " ")
    return Source(
        doc_id=str(md.get("doc_id", "")),
        section=str(md.get("section", "")),
        date=str(md.get("date", "")),
        version=str(md.get("version", "")),
        score=round(float(score), 4),
        snippet=snippet,
    )


def _build_context(scored) -> str:
    """Grounded context with data markers (sanitised against prompt injection)."""
    context, _sanitized = build_grounded_context(scored)
    return context


def _llm_says_dont_know(answer: str) -> bool:
    low = answer.lower()
    markers = [
        "нет ответа на этот вопрос",
        "в документах нет",
        "нет данных в документах",
        "нет информации в документах",
    ]
    return any(m in low for m in markers)


def _normalize_answer(answer: str) -> str:
    return answer.strip()


def _trace_hits(scored) -> list[RetrievalHit]:
    """Retrieval hits for a trace: ids/scores only, never document text."""
    return [
        RetrievalHit(
            doc_id=str(doc.metadata.get("doc_id", "")),
            section=str(doc.metadata.get("section", "")),
            score=round(float(score), 4),
            chunk_id=str(doc.metadata.get("chunk_id", "")),
        )
        for doc, score in scored
    ]


def _citations_from_answer(answer: str) -> list[str]:
    return [f"[{doc.strip()}, {section.strip()}]" for doc, section in _CITATION_RE.findall(answer)]


def answer_question(
    question: str,
    top_k: int | None = None,
    metadata_filter: dict | None = None,
    request_id: str | None = None,
    route: str = "search_docs",
) -> AskResponse:
    """Full RAG pipeline for a single question, leaving one trace per call."""
    settings = get_settings()
    request_id = request_id or new_request_id()
    start = time.perf_counter()

    # Guard 0: request limits (ТЗ §2.4).
    if question_too_long(question, settings.max_question_chars):
        _emit_trace(
            question=question, route=route, answer=QUESTION_TOO_LONG, retrieval=[],
            request_id=request_id, don_t_know=True,
            guardrails=["question_too_long"],
        )
        return AskResponse(
            answer=QUESTION_TOO_LONG, sources=[], dont_know=True,
            latency_ms=_elapsed_ms(start), request_id=request_id,
        )

    retrieval_watch = Stopwatch()
    scored = retrieve(question, top_k=top_k, metadata_filter=metadata_filter)
    retrieval_ms = retrieval_watch.ms()
    hits = _trace_hits(scored)

    if not scored:
        answer = AskResponse(
            answer=DONT_KNOW, sources=[], dont_know=True,
            latency_ms=_elapsed_ms(start), request_id=request_id,
        )
        _emit_trace(
            question=question, route=route, answer=DONT_KNOW, retrieval=[], request_id=request_id,
            retrieval_ms=retrieval_ms,
            don_t_know=True, guardrails=["no_retrieval"],
        )
        return answer

    top_score = scored[0][1]
    sources = [_to_source(doc, score) for doc, score in scored]

    # Guard 1: domain gate by retrieval score. Threshold is separate from the
    # retrieval relevance cut-off (see config: limits.domain_min_score).
    domain_threshold = (
        settings.domain_min_score
        if settings.domain_min_score is not None
        else settings.min_score
    )
    if is_out_of_domain(top_score, domain_threshold):
        answer = AskResponse(answer=DONT_KNOW, sources=sources, dont_know=True,
                             latency_ms=_elapsed_ms(start), request_id=request_id)
        _emit_trace(
            question=question, route=route, answer=DONT_KNOW, retrieval=hits,
            request_id=request_id, retrieval_ms=retrieval_ms,
            don_t_know=True, guardrails=["domain_gate"],
            meta={"domain_threshold": domain_threshold, "top_score": round(top_score, 4)},
        )
        return answer

    context, sanitized_lines = build_grounded_context(scored)
    user_prompt = build_answer_user_prompt(context, question)

    from app.llm import invoke as invoke_llm

    messages = [
        ("system", ANSWER_SYSTEM_PROMPT),
        ("human", user_prompt),
    ]
    flags: list[str] = ["injection_sanitized"] if sanitized_lines else []
    llm_watch = Stopwatch()
    try:
        result = invoke_llm(messages)
    except Exception as exc:
        _emit_trace(
            question=question, route=route, retrieval=hits, request_id=request_id,
            retrieval_ms=retrieval_ms,
            status="error", error=f"LLM call failed: {exc}", guardrails=flags,
        )
        raise RuntimeError(f"LLM call failed: {exc}") from exc
    llm_ms = llm_watch.ms()
    resp = result.response

    answer = _normalize_answer(getattr(resp, "content", str(resp)))

    # Guard 2: model itself says it doesn't know.
    dont_know = _llm_says_dont_know(answer)

    # Guard 3: an answer claiming to be grounded must carry at least one citation
    # that exists in the corpus (§2.4).
    answer, dont_know, flags = enforce_citation(answer, dont_know, flags)

    prompt_tokens, completion_tokens = usage_tokens(resp)

    _emit_trace(
        question=question, route=route, answer=answer, retrieval=hits,
        citations=_citations_from_answer(answer), request_id=request_id,
        retrieval_ms=retrieval_ms, llm_ms=llm_ms,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        don_t_know=dont_know, guardrails=flags,
        meta={
            "provider_used": result.provider,
            "fallbacks_used": result.fallbacks_used,
            "sanitized_lines": sanitized_lines,
        },
        model_provider=result.provider,
    )
    return AskResponse(
        answer=answer,
        sources=sources,
        dont_know=dont_know,
        latency_ms=_elapsed_ms(start),
        request_id=request_id,
    )


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _emit_trace(
    *,
    question: str,
    route: str,
    retrieval: list[RetrievalHit],
    request_id: str,
    answer: str = "",
    citations: list[str] | None = None,
    retrieval_ms: int = 0,
    llm_ms: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    don_t_know: bool = False,
    status: str = "ok",
    error: str | None = None,
    prompt_name: str = "answer",
    guardrails: list[str] | None = None,
    meta: dict | None = None,
    model_provider: str | None = None,
) -> None:
    """Build and emit one trace; never raises."""
    from app.tracing import build_event, emit

    event = build_event(
        question=question,
        route=route,
        answer=answer,
        retrieval=retrieval,
        citations=citations,
        don_t_know=don_t_know,
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        status=status,
        error=error,
        request_id=request_id,
        prompt_name=prompt_name,
        guardrails=guardrails,
        meta=meta,
        model_provider=model_provider,
    )
    emit(event)


def format_answer_with_sources(resp: AskResponse) -> str:
    """Render answer + a source list (markdown) for UI/CLI consumption."""
    lines = [resp.answer]
    if resp.sources:
        lines.append("\n**Источники:**")
        for s in resp.sources:
            lines.append(f"- [{s.doc_id}, {s.section}] (score={s.score})")
    return "\n".join(lines)
