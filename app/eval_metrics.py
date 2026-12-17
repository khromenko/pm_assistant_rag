"""Quality metrics for the eval harness (ТЗ §2.2).

Pure functions, no LLM and no index access, so they can be tested directly:

- citation validity: every ``[doc_id, section]`` exists in the corpus;
- citation accuracy (auto): the referenced section's text shares enough terms with
  the sentence that cites it (term-overlap heuristic, ТЗ §2.2);
- gate comparison against a saved baseline with a per-metric tolerance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

CITATION_RE = re.compile(r"\[([^\[\],]+?),\s*([^\]]+?)\]")
_WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z0-9\-]{3,}")
_STOP_WORDS = {
    "этот", "этого", "этому", "этом", "кото", "которая", "которое", "которые",
    "также", "если", "чтобы", "будет", "будут", "может", "можно", "нужно",
    "есть", "было", "были", "была", "был", "для", "при", "после", "перед",
    "между", "через", "тогда", "только", "более", "менее", "около", "согласно",
    "документ", "документах", "документа", "раздел", "источник",
}
SUPPORT_THRESHOLD = 0.25
STEM_LEN = 5


def terms(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "")} - _STOP_WORDS


def stems(text: str) -> set[str]:
    """Crude prefix stems: enough to match Russian inflections (дедупликации/дедупликация)."""
    return {word[:STEM_LEN] for word in terms(text)}


def split_citations(answer: str) -> list[tuple[str, str]]:
    return [(doc.strip(), section.strip()) for doc, section in CITATION_RE.findall(answer or "")]


def split_sentences(answer: str) -> list[str]:
    """Split text into sentences without breaking bracketed citations.

    A naive split on ``[.!?]\\s+`` cuts ``[07_status.md, 4. Принятые решения]`` in
    half, which silently broke the term-overlap check (and produced fake
    "unsupported citation" rows). Brackets are tracked explicitly.
    """
    pieces: list[str] = []
    buffer: list[str] = []
    depth = 0
    for index, char in enumerate(answer or ""):
        buffer.append(char)
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif depth == 0:
            next_char = answer[index + 1] if index + 1 < len(answer) else ""
            if char in ".!?" and (next_char == "" or next_char.isspace()):
                pieces.append("".join(buffer))
                buffer = []
            elif char == "\n":
                pieces.append("".join(buffer))
                buffer = []
    if buffer:
        pieces.append("".join(buffer))
    return [piece.strip() for piece in pieces if piece.strip()]


def split_paragraphs(answer: str) -> list[str]:
    return [part for part in re.split(r"\n\s*\n", answer or "") if part.strip()]


def sentences_with_citations(answer: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Split the answer into sentences and attach the citations found in each."""
    result: list[tuple[str, list[tuple[str, str]]]] = []
    for piece in split_sentences(answer):
        cites = split_citations(piece)
        if cites:
            result.append((piece, cites))
    return result


@dataclass
class SectionIndex:
    """doc_id -> list of (section_title, section_text)."""

    by_doc: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    @classmethod
    def from_documents(cls, documents: list[dict]) -> SectionIndex:
        index = cls()
        for item in documents:
            index.by_doc.setdefault(item["doc_id"], []).append(
                (item["section"], item.get("text", ""))
            )
        return index

    def doc_ids(self) -> set[str]:
        return set(self.by_doc)

    def section_text(self, doc_id: str, cited_section: str) -> str | None:
        """Lenient section lookup: exact, then substring in either direction."""
        found = self.find_section(doc_id, cited_section)
        return found[1] if found else None

    def find_section(self, doc_id: str, cited_section: str) -> tuple[str, str] | None:
        """Return (title, text) for a cited section, or None if it does not exist."""
        sections = self.by_doc.get(doc_id) or []
        for title, text in sections:
            if title == cited_section:
                return title, text
        for title, text in sections:
            if cited_section in title or title in cited_section:
                return title, text
        return None


@dataclass
class CitationCheck:
    total: int = 0
    existing: int = 0
    supported: int = 0
    invalid: list[tuple[str, str]] = field(default_factory=list)
    unsupported: list[tuple[str, str]] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return self.total > 0 and self.existing == self.total

    @property
    def all_supported(self) -> bool:
        return self.total > 0 and self.supported == self.total


def check_citations(answer: str, index: SectionIndex) -> CitationCheck:
    """Check existence and term-overlap support for every citation in the answer.

    Support is evaluated at paragraph level: a citation usually closes a bullet
    or a paragraph, so it is checked against every sentence of that paragraph and
    counts as supported if any of them overlaps the cited section. Sentence text
    excludes its own citation markers (doc ids inside ``[...]`` would otherwise
    leak into the term set), section titles count as part of the cited section,
    and stems absorb Russian inflection.
    """
    check = CitationCheck()
    for paragraph in split_paragraphs(answer):
        cites = split_citations(paragraph)
        if not cites:
            continue
        paragraph_stems = [stems(CITATION_RE.sub(" ", sentence)) for sentence in split_sentences(paragraph)]
        paragraph_stems = [item for item in paragraph_stems if item] or [stems(CITATION_RE.sub(" ", paragraph))]
        for doc_id, section in cites:
            check.total += 1
            found = index.find_section(doc_id, section)
            if found is None:
                check.invalid.append((doc_id, section))
                continue
            check.existing += 1
            title, text = found
            section_stems = stems(f"{title} {text}")
            if not section_stems:
                check.supported += 1
                continue
            overlaps = [len(item & section_stems) / len(item) for item in paragraph_stems]
            if max(overlaps) >= SUPPORT_THRESHOLD:
                check.supported += 1
            else:
                check.unsupported.append((doc_id, section))
    return check


# --- gate -------------------------------------------------------------------

GATE_METRICS = (
    "retrieval_hit_rate",
    "citation_validity",
    "groundedness",
    "dont_know_correctness",
    "answer_relevance",
)
# Метрика остаётся в отчёте, но не в гейте по умолчанию: на n=19 термовый
# оверлап даёт разброс ±16 п.п. между прогонами одного и того же кода
# (73.7% vs 89.5% при temperature 0), то есть шум больше допуска 2 п.п.
# Включается явно: evaluate.py --strict-citation.
STRICT_METRICS = ("citation_accuracy_auto",)
DEFAULT_TOLERANCE_PP = 2.0
LATENCY_TOLERANCE_PCT = 25.0


@dataclass
class GateProblem:
    metric: str
    baseline: float | None
    current: float | None
    limit: float
    reason: str

    def describe(self) -> str:
        base = "—" if self.baseline is None else f"{self.baseline:.4f}"
        cur = "—" if self.current is None else f"{self.current:.4f}"
        return f"{self.metric}: baseline={base} current={cur} ({self.reason})"


def compare_with_baseline(
    current: dict,
    baseline: dict,
    tolerance_pp: float = DEFAULT_TOLERANCE_PP,
    latency_tolerance_pct: float = LATENCY_TOLERANCE_PCT,
    check_latency: bool = False,
    strict_citation: bool = False,
) -> list[GateProblem]:
    """Return gate problems; empty list means the run may pass.

    A metric missing from either side is a failure, not a skip: an eval that
    stops measuring something must not silently pass the gate.

    Latency is gated only when ``check_latency=True``. На выборке 30 вопросов
    p95 ≈ «второй максимум»: два прогона одного и того же кода дали 2773 и 4136 мс,
    то есть шум выборки больше допуска 25%. Латентность контролируется нагрузочным
    профилем (сотни запросов), а в evals она информативна.
    """
    problems: list[GateProblem] = []
    metrics = GATE_METRICS + (STRICT_METRICS if strict_citation else ())

    for metric in metrics:
        base = baseline.get(metric)
        cur = current.get(metric)
        if base is None or cur is None:
            problems.append(
                GateProblem(metric, base, cur, 0.0, "metric missing on one side")
            )
            continue
        limit = float(base) - tolerance_pp / 100.0
        if float(cur) < limit:
            problems.append(
                GateProblem(
                    metric, float(base), float(cur), limit,
                    f"drop > {tolerance_pp:g} п.п.",
                )
            )

    if not check_latency:
        return problems

    base_p95 = baseline.get("latency_p95_ms")
    cur_p95 = current.get("latency_p95_ms")
    if base_p95 and cur_p95:
        limit = float(base_p95) * (1 + latency_tolerance_pct / 100.0)
        if float(cur_p95) > limit:
            problems.append(
                GateProblem(
                    "latency_p95_ms", float(base_p95), float(cur_p95), limit,
                    f"growth > {latency_tolerance_pct:g}%",
                )
            )

    return problems


def load_baseline(path: str | Path) -> dict:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # Baselines written by the harness keep the metrics at the top level.
    return data
