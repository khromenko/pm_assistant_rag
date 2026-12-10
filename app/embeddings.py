"""Embedding model factory (shared by the index backends and the retriever)."""
from __future__ import annotations

from functools import lru_cache


@lru_cache
def get_embeddings():
    """Cached e5 embeddings object (CPU, normalised for cosine similarity)."""
    from app.config import apply_hf_env, get_settings

    apply_hf_env()
    settings = get_settings()
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
