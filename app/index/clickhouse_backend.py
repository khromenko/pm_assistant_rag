"""ClickHouse backend for the vector index (ТЗ §2.9, second implementation).

Storage: one row per chunk with the embedding in ``Array(Float32)``; search is
brute-force ``cosineDistance`` on the server. On 10 documents / ~55 chunks that is
honest and predictable — no ANN index pretending to exist.

Talks to the ClickHouse HTTP interface with ``requests`` (already a dependency),
so no new lock entries. Every call is bounded by a timeout; a broken/unreachable
server surfaces as ``IndexUnavailable`` and the API returns 503 instead of 500.
"""
from __future__ import annotations

import json
from typing import Any

import requests

from app.embeddings import get_embeddings

E5_QUERY_PREFIX = "query: "


class IndexUnavailable(RuntimeError):
    """ClickHouse is down, unreachable or the table is missing."""


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


class ClickHouseIndex:
    name = "clickhouse"

    def __init__(
        self,
        url: str = "http://localhost:8123",
        database: str = "default",
        table: str = "rag_chunks",
        timeout: float = 30.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.database = database
        self.table = table
        self.timeout = timeout

    # --- low level ---------------------------------------------------------
    def _execute(
        self, sql: str, body: str | None = None, params: dict | None = None
    ) -> str:
        query_params = {"database": self.database, "query": sql}
        query_params.update(params or {})
        try:
            response = requests.post(
                f"{self.url}/",
                params=query_params,
                data=body.encode("utf-8") if body is not None else None,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise IndexUnavailable(f"ClickHouse is unreachable at {self.url}: {exc}") from exc
        if response.status_code != 200:
            raise IndexUnavailable(
                f"ClickHouse error {response.status_code}: {response.text[:300]}"
            )
        return response.text

    def _qualified_table(self) -> str:
        return f"`{self.database}`.`{self.table}`"

    # --- VectorIndex -------------------------------------------------------
    def ensure_schema(self) -> None:
        self._execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self._qualified_table()} (
                doc_id String,
                section String,
                date String,
                version String,
                chunk_id String,
                raw_text String,
                embedding Array(Float32)
            ) ENGINE = MergeTree ORDER BY (doc_id, chunk_id)
            """
        )

    def is_ready(self) -> bool:
        try:
            count = self._execute(f"SELECT count() FROM {self._qualified_table()}").strip()
        except IndexUnavailable:
            return False
        return count.isdigit() and int(count) > 0

    def build(self, texts: list[str], metadatas: list[dict]) -> int:
        self.ensure_schema()
        self._execute(f"TRUNCATE TABLE {self._qualified_table()}")
        embeddings = get_embeddings().embed_documents(texts)
        rows = []
        for vector, metadata in zip(embeddings, metadatas, strict=True):
            rows.append(
                json.dumps(
                    {
                        "doc_id": metadata.get("doc_id", ""),
                        "section": metadata.get("section", ""),
                        "date": metadata.get("date", ""),
                        "version": metadata.get("version", ""),
                        "chunk_id": metadata.get("chunk_id", ""),
                        "raw_text": metadata.get("raw_text", ""),
                        "embedding": [round(float(value), 6) for value in vector],
                    },
                    ensure_ascii=False,
                )
            )
        if rows:
            self._execute(
                f"INSERT INTO {self._qualified_table()} FORMAT JSONEachRow",
                body="\n".join(rows) + "\n",
            )
        return len(rows)

    def search_sql(self, k: int, metadata_filter: dict | None = None) -> str:
        """Build the SELECT; kept public so it can be unit-tested without a server."""
        where = ""
        allowed = {"doc_id", "section", "date", "version"}
        filters = {
            key: value
            for key, value in (metadata_filter or {}).items()
            if key in allowed and value
        }
        if filters:
            conditions = " AND ".join(
                f"{key} = '{_escape(str(value))}'" for key, value in sorted(filters.items())
            )
            where = f" WHERE {conditions}"
        return (
            "SELECT doc_id, section, date, version, chunk_id, raw_text, "
            "cosineDistance(embedding, {embedding:Array(Float32)}) AS distance "
            f"FROM {self._qualified_table()}{where} "
            f"ORDER BY distance ASC LIMIT {int(k)} FORMAT JSONEachRow"
        )

    def search(
        self, question: str, k: int, metadata_filter: dict | None = None
    ) -> list[tuple[Any, float]]:
        from langchain_core.documents import Document

        vector = get_embeddings().embed_query(E5_QUERY_PREFIX + question)
        # ClickHouse HTTP binds query parameters via `param_<name>` in the URL;
        # the POST body is reserved for INSERT payloads.
        rows_text = self._execute(
            self.search_sql(k, metadata_filter),
            params={
                "param_embedding": json.dumps([round(float(value), 6) for value in vector])
            },
        )
        scored: list[tuple[Any, float]] = []
        for line in rows_text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            document = Document(
                page_content=row.get("raw_text", ""),
                metadata={
                    "doc_id": row.get("doc_id", ""),
                    "section": row.get("section", ""),
                    "date": row.get("date", ""),
                    "version": row.get("version", ""),
                    "chunk_id": row.get("chunk_id", ""),
                    "raw_text": row.get("raw_text", ""),
                },
            )
            score = 1.0 - float(row.get("distance", 1.0))  # cosineDistance = 1 - cos
            scored.append((document, max(0.0, min(1.0, score))))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored
