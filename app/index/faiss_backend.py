"""FAISS backend: local index files (default storage, no external services)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.embeddings import get_embeddings

E5_QUERY_PREFIX = "query: "


class FaissIndex:
    name = "faiss"

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._cached_store = None

    def is_ready(self) -> bool:
        return (self.path / "index.faiss").exists()

    def _store(self):
        if self._cached_store is None:
            if not self.is_ready():
                raise FileNotFoundError(
                    f"FAISS index not found at {self.path}. Run: python scripts/ingest.py"
                )
            from langchain_community.vectorstores import FAISS

            self._cached_store = FAISS.load_local(
                str(self.path), get_embeddings(), allow_dangerous_deserialization=True
            )
        return self._cached_store

    def search(
        self, question: str, k: int, metadata_filter: dict | None = None
    ) -> list[tuple[Any, float]]:
        results = self._store().similarity_search_with_score(
            E5_QUERY_PREFIX + question, k=k, filter=metadata_filter
        )
        scored = [(doc, 1.0 - distance / 2.0) for doc, distance in results]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def build(self, texts: list[str], metadatas: list[dict]) -> int:
        from langchain_community.vectorstores import FAISS

        store = FAISS.from_texts(texts, get_embeddings(), metadatas=metadatas)
        self.path.mkdir(parents=True, exist_ok=True)
        store.save_local(str(self.path))
        self._cached_store = None
        return len(texts)
