"""Vector index facade (ТЗ §2.9): one interface, two storage backends.

The retrieval pipeline talks to ``VectorIndex`` only; ``faiss`` (local files,
default) and ``clickhouse`` (server, behind a config flag) are interchangeable.
Search returns ``(document, score)`` pairs with score in [0, 1], higher is better.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class VectorIndex(Protocol):
    """What the retriever and the ingest script need from a storage backend."""

    name: str

    def is_ready(self) -> bool: ...

    def search(
        self, question: str, k: int, metadata_filter: dict | None = None
    ) -> list[tuple[Any, float]]: ...

    def build(self, texts: list[str], metadatas: list[dict]) -> int: ...


@lru_cache(maxsize=8)
def _build_index(backend: str, cache_key: str) -> VectorIndex:
    if backend == "faiss":
        from app.index.faiss_backend import FaissIndex

        return FaissIndex(Path(cache_key))

    if backend == "clickhouse":
        from app.config import get_settings

        settings = get_settings()
        from app.index.clickhouse_backend import ClickHouseIndex

        assert cache_key  # url|database|table, keeps the cache key honest
        return ClickHouseIndex(
            url=settings.clickhouse_url,
            database=settings.clickhouse_database,
            table=settings.clickhouse_table,
            timeout=settings.llm_timeout_s,
        )

    raise ValueError(f"Unknown INDEX_BACKEND={backend!r}; expected faiss | clickhouse")


def get_index() -> VectorIndex:
    from app.config import get_settings

    settings = get_settings()
    backend = (settings.index_backend or "faiss").lower()
    if backend == "faiss":
        cache_key = str(settings.index_path)
    elif backend == "clickhouse":
        cache_key = (
            f"{settings.clickhouse_url}|{settings.clickhouse_database}|"
            f"{settings.clickhouse_table}"
        )
    else:
        raise ValueError(f"Unknown INDEX_BACKEND={backend!r}; expected faiss | clickhouse")
    return _build_index(backend, cache_key)


def reset_index() -> None:
    _build_index.cache_clear()
