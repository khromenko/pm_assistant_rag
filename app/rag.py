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
from app.prompts import (
    ANSWER_SYSTEM_PROMPT,
    DONT_KNOW,
    build_answer_user_prompt,
)
from app.schemas import AskResponse, Source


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
    parts = []
    for doc, _ in scored:
        md = doc.metadata
        raw = md.get("raw_text", doc.page_content)
        parts.append(f"[{md.get('doc_id', '')}, {md.get('section', '')}]\n{raw}")
    return "\n\n".join(parts)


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


def answer_question(question: str, top_k: int | None = None, metadata_filter: dict | None = None) -> AskResponse:
    """Full RAG pipeline for a single question."""
    settings = get_settings()
    start = time.perf_counter()

    scored = retrieve(question, top_k=top_k, metadata_filter=metadata_filter)
    if not scored:
        return AskResponse(answer=DONT_KNOW, sources=[], dont_know=True,
                           latency_ms=int((time.perf_counter() - start) * 1000))

    top_score = scored[0][1]
    sources = [_to_source(doc, score) for doc, score in scored]

    # Guard 1: nothing relevant enough.
    if top_score < settings.min_score:
        return AskResponse(answer=DONT_KNOW, sources=sources, dont_know=True,
                           latency_ms=int((time.perf_counter() - start) * 1000))

    context = _build_context(scored)
    user_prompt = build_answer_user_prompt(context, question)

    from app.config import get_llm

    llm = get_llm()
    messages = [
        ("system", ANSWER_SYSTEM_PROMPT),
        ("human", user_prompt),
    ]
    try:
        resp = llm.invoke(messages)
    except Exception as exc:  # noqa: BLE001 - surface actionable error
        raise RuntimeError(f"LLM call failed: {exc}") from exc

    answer = _normalize_answer(getattr(resp, "content", str(resp)))

    # Guard 2: model itself says it doesn't know.
    dont_know = _llm_says_dont_know(answer)
    return AskResponse(
        answer=answer,
        sources=sources,
        dont_know=dont_know,
        latency_ms=int((time.perf_counter() - start) * 1000),
    )


def format_answer_with_sources(resp: AskResponse) -> str:
    """Render answer + a source list (markdown) for UI/CLI consumption."""
    lines = [resp.answer]
    if resp.sources:
        lines.append("\n**Источники:**")
        for s in resp.sources:
            lines.append(f"- [{s.doc_id}, {s.section}] (score={s.score})")
    return "\n".join(lines)
