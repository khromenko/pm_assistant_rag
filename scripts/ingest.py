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
from app.corpus import E5_PASSAGE_PREFIX, DocMeta, load_documents  # noqa: E402

__all__ = ["DocMeta", "load_documents", "build_chunks", "build_index", "get_embeddings"]

# Parsing lives in app/corpus.py so the runtime citation check and the index
# build share one definition of section titles. Kept imported here for the
# scripts' public surface.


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
