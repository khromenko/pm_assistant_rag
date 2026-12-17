"""Agent layer: tools, deterministic router, weekly status generation.

Design (per spec):
- ``get_open_risks`` and ``get_dependencies`` parse the markdown tables
  deterministically (no LLM) for precision and predictable demo behaviour.
- ``generate_weekly_status`` synthesizes a structured report via RAG + LLM.
- ``route`` is a deterministic keyword router by default; ``ROUTER_MODE=llm``
  switches to an LLM-based tool choice (kept as a flag).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

from app.config import get_settings
from app.prompts import WEEKLY_STATUS_PROMPT, build_weekly_status_user_prompt
from app.rag import _build_context, retrieve
from app.schemas import Source, WeeklyStatusResponse
from app.tracing import (
    RetrievalHit,
    Stopwatch,
    build_event,
    emit,
    new_request_id,
    usage_tokens,
)


RISKS_DOC = "03_risks.md"
DEPENDENCIES_DOC = "04_dependencies.md"


# --------------------------------------------------------------------------
# Markdown table parsing helpers
# --------------------------------------------------------------------------
def _read_doc(doc_id: str) -> str:
    settings = get_settings()
    path = settings.docs_path / doc_id
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    return path.read_text(encoding="utf-8")


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _find_table(text: str, header_keyword: str) -> tuple[list[str], list[list[str]]]:
    """Return (headers, rows) of the first table whose header contains keyword."""
    lines = text.splitlines()
    header: list[str] | None = None
    rows: list[list[str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("|") and header_keyword.lower() in line.lower():
            header = _split_row(line)
            i += 2  # skip separator row
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            break
        i += 1
    return header or [], rows


@dataclass
class Risk:
    id: str
    title: str
    owner: str
    status: str
    probability: str = ""
    impact: str = ""


@dataclass
class Dependency:
    id: str
    from_stream: str
    to_stream: str
    criticality: str
    status: str
    owner: str


@dataclass
class ToolResult:
    """Result of invoking a tool: structured payload + cited sources."""

    tool: str
    data: dict
    sources: list[Source] = field(default_factory=list)
    text: str = ""


def _source(doc_id: str, section: str, score: float = 1.0, snippet: str = "") -> Source:
    return Source(doc_id=doc_id, section=section, score=score, snippet=snippet)


def _source_hits(sources: list[Source]) -> list[RetrievalHit]:
    """Trace hits for deterministic tools (no retriever involved: score = 1.0)."""
    return [
        RetrievalHit(doc_id=s.doc_id, section=s.section, score=s.score) for s in sources
    ]


def _trace_tool(
    *,
    tool: str,
    question: str,
    request_id: str | None,
    text: str,
    sources: list[Source],
    latency_ms: int,
    phase: str = "retrieval",
    status: str = "ok",
    error: str | None = None,
    guardrails: list[str] | None = None,
    prompt_name: str = "answer",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    don_t_know: bool = False,
) -> str:
    """Emit a trace for a tool call and return the request id used.

    ``phase`` says where the measured latency belongs: deterministic table
    parsing counts as retrieval work, an LLM-composed report counts as llm.
    """
    rid = request_id or new_request_id()
    emit(
        build_event(
            question=question,
            route=tool,
            answer=text,
            retrieval=_source_hits(sources),
            request_id=rid,
            retrieval_ms=latency_ms if phase == "retrieval" else 0,
            llm_ms=latency_ms if phase == "llm" else 0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            don_t_know=don_t_know,
            status=status,
            error=error,
            prompt_name=prompt_name,
            guardrails=guardrails,
        )
    )
    return rid


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
def get_open_risks(
    project: str = "Project Dfast",
    request_id: str | None = None,
    question: str | None = None,
) -> ToolResult:
    """Parse the open-risks table from 03_risks.md."""
    watch = Stopwatch()
    text = _read_doc(RISKS_DOC)
    headers, rows = _find_table(text, "риск")
    risks: list[Risk] = []
    for row in rows:
        # Expected columns: ID | Риск | Вероятность | Влияние | Владелец | Статус | Источник
        if len(row) < 6:
            continue
        status = row[5]
        if "открыт" not in status.lower():
            continue
        risks.append(
            Risk(
                id=row[0],
                title=row[1],
                probability=row[2],
                impact=row[3],
                owner=row[4],
                status=status,
            )
        )
    lines = ["**Открытые риски и владельцы:**"]
    for r in risks:
        lines.append(
            f"- {r.id} — {r.title} — владелец: {r.owner} "
            f"(вероятность: {r.probability}, влияние: {r.impact}) "
            f"[{RISKS_DOC}, Реестр открытых рисков]"
        )
    if not risks:
        lines.append("- нет данных в документах")
    result = ToolResult(
        tool="get_open_risks",
        data={"risks": [r.__dict__ for r in risks]},
        sources=[_source(RISKS_DOC, "Реестр открытых рисков")],
        text="\n".join(lines),
    )
    _trace_tool(
        tool=result.tool,
        question=question or f"открытые риски (project={project})",
        request_id=request_id,
        text=result.text,
        sources=result.sources,
        latency_ms=watch.ms(),
        don_t_know=not risks,
    )
    return result


def get_dependencies(
    project: str = "Project Dfast",
    request_id: str | None = None,
    question: str | None = None,
) -> ToolResult:
    """Parse the dependency matrix from 04_dependencies.md."""
    watch = Stopwatch()
    text = _read_doc(DEPENDENCIES_DOC)
    headers, rows = _find_table(text, "от поток")
    deps: list[Dependency] = []
    for row in rows:
        if len(row) < 6:
            continue
        deps.append(
            Dependency(
                id=row[0],
                from_stream=row[1],
                to_stream=row[2],
                criticality=row[3],
                status=row[4],
                owner=row[5],
            )
        )
    critical = [d for d in deps if "критич" in d.criticality.lower() or "блокир" in d.status.lower()]
    lines = ["**Критичные зависимости между потоками:**"]
    for d in critical:
        lines.append(
            f"- {d.id}: {d.from_stream} → {d.to_stream} — критичность: {d.criticality}, "
            f"статус: {d.status}, владелец: {d.owner} "
            f"[{DEPENDENCIES_DOC}, Матрица зависимостей]"
        )
    if not critical:
        lines.append("- нет данных в документах")
    result = ToolResult(
        tool="get_dependencies",
        data={"dependencies": [d.__dict__ for d in critical]},
        sources=[_source(DEPENDENCIES_DOC, "Матрица зависимостей")],
        text="\n".join(lines),
    )
    _trace_tool(
        tool=result.tool,
        question=question or f"критичные зависимости (project={project})",
        request_id=request_id,
        text=result.text,
        sources=result.sources,
        latency_ms=watch.ms(),
        don_t_know=not critical,
    )
    return result


def search_docs(query: str, top_k: int | None = None, request_id: str | None = None) -> ToolResult:
    """Grounded RAG answer with citations (tracing happens inside the pipeline)."""
    from app.rag import answer_question

    resp = answer_question(query, top_k=top_k, request_id=request_id, route="search_docs")
    return ToolResult(
        tool="search_docs",
        data={"answer": resp.answer, "dont_know": resp.dont_know,
              "request_id": resp.request_id},
        sources=resp.sources,
        text=resp.answer,
    )


def _fresh_status_doc_ids() -> list[str]:
    """Return status documents sorted oldest -> newest by date in filename."""
    settings = get_settings()
    docs = sorted(settings.docs_path.glob("status_*.md"))
    return [d.name for d in docs]


def generate_weekly_status(
    project: str = "Project Dfast",
    period: str | None = None,
    request_id: str | None = None,
    question: str | None = None,
) -> WeeklyStatusResponse:
    """Synthesize a weekly status from the latest status + related docs via RAG+LLM.

    Retrieves context relevant to the five status sections and asks the LLM to
    produce a structured markdown report with citations. Ensures at least 3
    source documents are represented when available.
    """
    start = time.perf_counter()
    request_id = request_id or new_request_id()
    trace_question = question or f"недельный статус (project={project})"
    settings = get_settings()

    # Pull context: the latest status doc plus risks, dependencies, meeting notes,
    # roadmap. We retrieve per-section to keep evidence balanced.
    queries = [
        "прогресс с прошлой недели что изменилось статус",
        "открытые риски и владельцы",
        "блокеры и зависимости критичные",
        "принятые решения",
        "следующие шаги action items",
    ]
    merged: dict[str, tuple] = {}  # doc_id::section -> (doc, best_score)
    retrieval_watch = Stopwatch()
    for q in queries:
        for doc, score in retrieve(q, top_k=settings.top_k):
            key = f"{doc.metadata.get('doc_id')}::{doc.metadata.get('section')}"
            if key not in merged or score > merged[key][1]:
                merged[key] = (doc, score)

    # Bias toward the freshest status doc: ensure it is included.
    status_ids = _fresh_status_doc_ids()
    latest_status = status_ids[-1] if status_ids else None

    scored = sorted(merged.values(), key=lambda x: x[1], reverse=True)

    # Guarantee latest status doc presence.
    if latest_status and not any(d.metadata.get("doc_id") == latest_status for d, _ in scored):
        for doc, score in retrieve("недельный статус прогресс риски блокеры решения шаги", top_k=settings.top_k):
            if doc.metadata.get("doc_id") == latest_status:
                scored.insert(0, (doc, score))
                break

    sources = [
        Source(
            doc_id=str(d.metadata.get("doc_id", "")),
            section=str(d.metadata.get("section", "")),
            date=str(d.metadata.get("date", "")),
            version=str(d.metadata.get("version", "")),
            score=round(float(s), 4),
            snippet=str(d.metadata.get("raw_text", d.page_content))[:200],
        )
        for d, s in scored
    ]
    hits = _source_hits(sources)
    retrieval_ms = retrieval_watch.ms()

    distinct_docs = {s.doc_id for s in sources}
    if len(distinct_docs) < 3:
        # Not enough cross-document coverage: degrade gracefully.
        report = (
            "# Недельный статус\n\n"
            "Не удалось собрать статус из 3+ документов — "
            "нет данных в документах (проверьте индекс)."
        )
        _trace_tool(
            tool="generate_weekly_status",
            question=trace_question,
            request_id=request_id,
            text=report,
            sources=sources,
            latency_ms=retrieval_ms,
            prompt_name="weekly_status",
            don_t_know=True,
            guardrails=["needs_3_docs"],
        )
        return WeeklyStatusResponse(report_md=report, sources=sources,
                                    latency_ms=int((time.perf_counter() - start) * 1000),
                                    request_id=request_id)

    context = _build_context(scored)
    user_prompt = build_weekly_status_user_prompt(context)

    from app.llm import invoke as invoke_llm

    messages = [
        ("system", WEEKLY_STATUS_PROMPT),
        ("human", user_prompt),
    ]
    llm_watch = Stopwatch()
    try:
        result = invoke_llm(messages)
    except Exception as exc:  # noqa: BLE001
        _trace_tool(
            tool="generate_weekly_status",
            question=trace_question,
            request_id=request_id,
            text="",
            sources=sources,
            latency_ms=retrieval_ms,
            prompt_name="weekly_status",
            status="error",
            error=f"LLM call failed: {exc}",
        )
        raise RuntimeError(f"LLM call failed: {exc}") from exc
    llm_ms = llm_watch.ms()
    resp = result.response

    report = getattr(resp, "content", str(resp)).strip()
    if period:
        report = f"*Период: {period}*\n\n" + report

    # Same citation rule as /ask: a report claiming to be grounded must cite at
    # least one section that exists in the corpus (§2.4).
    from app.guardrails import enforce_citation

    report, dont_know, report_flags = enforce_citation(report, False)

    prompt_tokens, completion_tokens = usage_tokens(resp)
    from app.rag import _citations_from_answer

    emit(
        build_event(
            question=trace_question,
            route="generate_weekly_status",
            answer=report,
            retrieval=hits,
            citations=_citations_from_answer(report),
            request_id=request_id,
            retrieval_ms=retrieval_ms,
            llm_ms=llm_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_name="weekly_status",
            don_t_know=dont_know,
            guardrails=report_flags,
            meta={"provider_used": result.provider, "fallbacks_used": result.fallbacks_used},
            model_provider=result.provider,
        )
    )
    return WeeklyStatusResponse(
        report_md=report,
        sources=sources,
        latency_ms=int((time.perf_counter() - start) * 1000),
        request_id=request_id,
    )


# --------------------------------------------------------------------------
# Deterministic router
# --------------------------------------------------------------------------
_RISK_KW = ("риск", "риски", "рисков", "owner риска", "владел")
_DEP_KW = ("зависимост", "depend", "связи между поток")
_STATUS_KW = ("недельный статус", "статус проект", "сгенерир", "weekly status", "собери статус")


def route_deterministic(question: str, request_id: str | None = None) -> ToolResult:
    """Keyword-based tool routing (stable, predictable for demos)."""
    q = question.lower()
    if any(k in q for k in _STATUS_KW):
        resp = generate_weekly_status(request_id=request_id, question=question)
        return ToolResult(
            tool="generate_weekly_status",
            data={"report_md": resp.report_md},
            sources=resp.sources,
            text=resp.report_md,
        )
    if any(k in q for k in _DEP_KW):
        return get_dependencies(request_id=request_id, question=question)
    if any(k in q for k in _RISK_KW):
        return get_open_risks(request_id=request_id, question=question)
    return search_docs(question, request_id=request_id)


def route_llm(question: str, request_id: str | None = None) -> ToolResult:
    """LLM-based tool selection (flag ROUTER_MODE=llm). Falls back to search."""
    from app.config import get_llm
    from app.prompts import AGENT_SYSTEM_PROMPT

    tool_desc = (
        "Доступные инструменты:\n"
        "- search_docs: поиск ответа по документам (общие вопросы).\n"
        "- get_open_risks: открытые риски и владельцы.\n"
        "- get_dependencies: критичные зависимости между потоками.\n"
        "- generate_weekly_status: недельный статус.\n"
        "Верни ТОЛЬКО имя инструмента одной строкой."
    )
    llm = get_llm()
    resp = llm.invoke(
        [("system", AGENT_SYSTEM_PROMPT), ("human", f"{tool_desc}\n\nВопрос: {question}")]
    )
    choice = getattr(resp, "content", "").strip().lower()

    if "generate_weekly_status" in choice or "недельный статус" in choice:
        resp = generate_weekly_status(request_id=request_id, question=question)
        return ToolResult(
            tool="generate_weekly_status",
            data={"report_md": resp.report_md},
            sources=resp.sources,
            text=resp.report_md,
        )
    if "get_dependencies" in choice:
        return get_dependencies(request_id=request_id, question=question)
    if "get_open_risks" in choice:
        return get_open_risks(request_id=request_id, question=question)
    return search_docs(question, request_id=request_id)


def route(question: str, request_id: str | None = None) -> ToolResult:
    """Route a question to a tool based on configured mode."""
    settings = get_settings()
    if settings.router_mode.lower() == "llm":
        try:
            return route_llm(question, request_id=request_id)
        except Exception:  # noqa: BLE001 - fall back to deterministic
            return route_deterministic(question, request_id=request_id)
    return route_deterministic(question, request_id=request_id)


@lru_cache
def available_tools() -> tuple[str, ...]:
    return ("search_docs", "get_open_risks", "get_dependencies", "generate_weekly_status")
