"""Document ingestion: load markdown -> split -> embed -> FAISS index.

Parses each markdown document into section-aware chunks with metadata:
doc_id, section, date, version, chunk_id.

Run:
    uv run python scripts/ingest.py

The FAISS index is saved to settings.index_path so that the API/app can load it
at startup. Embeddings use intfloat/multilingual-e5-small; for e5 we prefix
passages with "passage: " and queries with "query: ".
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running as a script: add project root to sys.path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402  (after sys.path tweak)


E5_PASSAGE_PREFIX = "passage: "


@dataclass
class DocMeta:
    doc_id: str
    date: str = ""
    version: str = ""


def _parse_front_meta(text: str) -> DocMeta:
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


def _split_by_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section_title, section_body) by '## ' headers.

    Content before the first '## ' is a document "header" (title, metadata).
    It is merged into the first real section so it does not become a standalone
    chunk that semantically competes with content sections.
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
        # No '## ' sections: single section with whole body.
        whole = "\n".join(header_body).strip()
        if whole:
            sections.append((doc_title or "Общее", whole))
        return sections

    # Merge document header (title + metadata lines) and its title into the
    # first section title so the section is discoverable by title keywords.
    header_text = "\n".join(header_body).strip()
    if header_text:
        first_title, first_body = sections[0]
        prefix_title = doc_title or first_title
        merged_title = f"{prefix_title} — {first_title}" if first_title else prefix_title
        sections[0] = (merged_title, header_text + "\n\n" + first_body)
    return sections


def load_documents(docs_path: Path) -> list[dict]:
    """Load all .md docs, each split into sections with metadata."""
    docs: list[dict] = []
    for path in sorted(docs_path.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta = _parse_front_meta(text)
        doc_id = meta.doc_id or path.name
        for section, body in _split_by_sections(text):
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


def build_chunks(sections: list[dict], chunk_size: int, chunk_overlap: int) -> tuple[list[str], list[dict]]:
    """Split section bodies into overlapping chunks, keeping section metadata.

    The section title is prepended to the embedded text so that a chunk is
    semantically anchored to its section (improves retrieval of, e.g.,
    "Изменения за последние две недели"). ``raw_text`` keeps the original body
    for citation snippets without the synthetic title prefix.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    texts: list[str] = []
    metadatas: list[dict] = []
    for sec in sections:
        title = sec["section"].strip()
        pieces = splitter.split_text(sec["text"])
        for i, piece in enumerate(pieces):
            # Embed title + body, but keep raw body for snippets/citations.
            embed_text = f"{title}\n{piece}" if title else piece
            texts.append(E5_PASSAGE_PREFIX + embed_text)
            metadatas.append(
                {
                    "doc_id": sec["doc_id"],
                    "section": sec["section"],
                    "date": sec["date"],
                    "version": sec["version"],
                    "chunk_id": f"{sec['doc_id']}::{sec['section']}::{i}",
                    "raw_text": piece,
                }
            )
    return texts, metadatas


def get_embeddings():
    """Local e5 embeddings (downloads model to HF cache on first run)."""
    from app.config import apply_hf_env

    apply_hf_env()
    settings = get_settings()
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(save: bool = True) -> int:
    """Build and optionally persist the FAISS index. Returns chunk count."""
    settings = get_settings()
    docs_path = settings.docs_path
    if not docs_path.exists():
        raise FileNotFoundError(f"Docs path not found: {docs_path}")

    sections = load_documents(docs_path)
    if not sections:
        raise RuntimeError(f"No markdown documents found in {docs_path}")

    texts, metadatas = build_chunks(sections, settings.chunk_size, settings.chunk_overlap)
    embeddings = get_embeddings()

    from langchain_community.vectorstores import FAISS

    store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    if save:
        settings.index_path.mkdir(parents=True, exist_ok=True)
        store.save_local(str(settings.index_path))
    return len(texts)


def main() -> None:
    count = build_index(save=True)
    settings = get_settings()
    print(f"Indexed {count} chunks into {settings.index_path}")


if __name__ == "__main__":
    main()
