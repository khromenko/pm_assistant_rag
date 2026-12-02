"""Application configuration and provider-agnostic LLM factory.

Reads settings from environment / .env. LLM access is abstracted behind
``get_llm`` so that switching provider (DeepSeek -> GigaChat -> OpenAI/Ollama)
requires only env changes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime settings. Values come from env or a local ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM ---
    llm_provider: str = Field(default="deepseek")  # deepseek | openai | gigachat | ollama
    llm_model: str = Field(default="deepseek-chat")
    llm_temperature: float = Field(default=0.1)

    deepseek_api_key: str = Field(default="")
    deepseek_base_url: str = Field(default="https://api.deepseek.com")

    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="")

    gigachat_client_id: str = Field(default="")
    gigachat_client_secret: str = Field(default="")
    gigachat_scope: str = Field(default="GIGACHAT_API_PERS")

    ollama_base_url: str = Field(default="http://localhost:11434")

    # --- RAG ---
    embed_model: str = Field(default="intfloat/multilingual-e5-small")
    chunk_size: int = Field(default=700)
    chunk_overlap: int = Field(default=100)
    top_k: int = Field(default=4)
    min_score: float = Field(default=0.30)

    # --- Paths ---
    index_path: Path = Field(default=Path("./faiss_index"))
    docs_path: Path = Field(default=Path("./data/docs"))

    # --- Agent ---
    router_mode: str = Field(default="deterministic")  # deterministic | llm

    # --- HF cache (optional) ---
    hf_home: str | None = Field(default=None)
    # When True, force HF libraries to work offline from the local cache
    # (no HEAD/GET metadata requests to huggingface.co). Set HF_OFFLINE=false
    # to allow online checks. The embedding model must already be cached.
    hf_offline: bool = Field(default=True)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()


def apply_hf_env() -> None:
    """Apply HF-related environment variables before loading models.

    - HF_HOME: cache location (if configured).
    - HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE: avoid network metadata pings when
      the model is already cached locally (default: offline).
    Safe to call multiple times.
    """
    settings = get_settings()
    if settings.hf_home:
        os.environ.setdefault("HF_HOME", settings.hf_home)
    if settings.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        # Quiet expected "Cannot reach the Hub ... Using cache" warnings in offline mode.
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import logging

        logging.getLogger("huggingface_hub.hf_api").setLevel(logging.ERROR)
    # Reduce HF telemetry/noise regardless.
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def get_llm():
    """Build an LLM client for the configured provider (lazy imports).

    Returns a LangChain chat model supporting ``.invoke(messages)``.
    """
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider in {"deepseek", "openai"}:
        from langchain_openai import ChatOpenAI

        if provider == "deepseek":
            api_key = settings.deepseek_api_key
            base_url = settings.deepseek_base_url
        else:
            api_key = settings.openai_api_key
            base_url = settings.openai_base_url or None

        if not api_key:
            raise RuntimeError(
                f"API key for provider '{provider}' is not set. "
                f"Fill the corresponding variable in .env."
            )
        return ChatOpenAI(
            model=settings.llm_model,
            api_key=api_key,
            base_url=base_url,
            temperature=settings.llm_temperature,
        )

    if provider == "gigachat":
        # GigaChat provider (next stage). Requires langchain-gigachat.
        try:
            from langchain_gigachat.chat_models import GigaChat
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "GigaChat provider requires 'langchain-gigachat'. "
                "Install it and provide GIGACHAT_CLIENT_ID/SECRET."
            ) from exc

        return GigaChat(
            credentials=settings.gigachat_client_secret,
            scope=settings.gigachat_scope,
            model=settings.llm_model if settings.llm_model != "deepseek-chat" else "GigaChat",
            temperature=settings.llm_temperature,
            verify_ssl_certs=False,
        )

    if provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
        )

    raise RuntimeError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
