"""Corpus parsing and a cached section index (runtime, not only evals).

Markdown parsing lives here so that ``scripts/ingest.py`` (index build) and the
runtime guardrails (citation validity) use the same section titles — otherwise a
citation could be "valid" for the eval and "invalid" for the API.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.eval_metrics import SectionIndex

E5_PASSAGE_PREFIX = "passage: "


@dataclass
class DocMeta:
    doc_id: str
    date: str = ""
    version: str = ""


def parse_front_meta(text: str) -> DocMeta:
    """Extract doc_id, date, version from the '**key:** value' header lines."""
    doc_id = ""
    date = ""
    version = ""
    for line in text.splitlines()[:30]:
        low = line.lower()
        if "**doc_id:**" in low:
            doc_id = line.split(":", 1)[1].strip().strip("*").strip()
        elif "**дата:**" in low:
            date = line.split(":", 1)[1].strip().strip("*").strip()
        elif "**версия:**" in low:
            version = line.split(":", 1)[1].strip().strip("*").strip()
    return DocMeta(doc_id=doc_id, date=date, version=version)


def split_by_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section_title, section_body) by '## ' headers.

    Content before the first '## ' is a document header (title, metadata) and is
    merged into the first real section so it does not become a standalone chunk
    that competes with content sections.
    """
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = ""
    current_body: list[str] = []
    header_body: list[str] = []
    doc_title = ""

    def flush() -> None:
        body = "\n".join(current_body).strip()
        if body:
            sections.append((current_title or "Общее", body))

    for line in lines:
        if line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            current_body = []
        elif line.startswith("# "):
            doc_title = line[2:].strip()
        else:
            if current_title:
                current_body.append(line)
            else:
                header_body.append(line)
    flush()

    if not sections:
        whole = "\n".join(header_body).strip()
        if whole:
            sections.append((doc_title or "Общее", whole))
        return sections

    header_text = "\n".join(header_body).strip()
    if header_text:
        first_title, first_body = sections[0]
        prefix_title = doc_title or first_title
        merged_title = f"{prefix_title} — {first_title}" if first_title else prefix_title
        sections[0] = (merged_title, header_text + "\n\n" + first_body)
    return sections


def load_documents(docs_path: Path | str) -> list[dict]:
    """Load all .md docs, each split into sections with metadata."""
    docs: list[dict] = []
    for path in sorted(Path(docs_path).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta = parse_front_meta(text)
        doc_id = meta.doc_id or path.name
        for section, body in split_by_sections(text):
            docs.append(
                {
                    "doc_id": doc_id,
                    "section": section,
                    "date": meta.date,
                    "version": meta.version,
                    "text": body,
                }
            )
    return docs


@lru_cache(maxsize=4)
def section_index(docs_path: str) -> SectionIndex:
    """Cached doc_id -> sections index for citation validation at runtime."""
    return SectionIndex.from_documents(load_documents(docs_path))


def clear_corpus_cache() -> None:
    section_index.cache_clear()
