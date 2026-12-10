"""Application configuration and provider-agnostic LLM factory.

Settings are layered: environment / ``.env`` (highest priority) override values
from ``config.yaml``, which in turn override the built-in defaults. All
quality-affecting knobs (model, temperature, top-k, ``MIN_SCORE``, chunking,
index/trace backends) live in ``config.yaml`` (ТЗ §2.6).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


# YAML key (nested) -> Settings field name.
YAML_FIELDS: dict[str, tuple[str, ...]] = {
    "llm_provider": ("llm", "provider"),
    "llm_model": ("llm", "model"),
    "llm_temperature": ("llm", "temperature"),
    "embed_model": ("rag", "embed_model"),
    "chunk_size": ("rag", "chunk_size"),
    "chunk_overlap": ("rag", "chunk_overlap"),
    "top_k": ("rag", "top_k"),
    "min_score": ("rag", "min_score"),
    "index_path": ("paths", "index_path"),
    "docs_path": ("paths", "docs_path"),
    "prompts_dir": ("paths", "prompts_dir"),
    "index_backend": ("index", "backend"),
    "trace_backend": ("traces", "backend"),
    "trace_path": ("traces", "path"),
    "router_mode": ("agent", "router_mode"),
    "cost_usd_rub_rate": ("cost", "usd_rub_rate"),
}


def config_file_path() -> Path:
    """Path to the YAML config (``CONFIG_FILE`` env var, default ``./config.yaml``)."""
    return Path(os.environ.get("CONFIG_FILE", "config.yaml"))


class YamlProjectSettingsSource(PydanticBaseSettingsSource):
    """Reads ``config.yaml`` and flattens it into Settings field names."""

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._path = config_file_path()

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        # Values are provided in bulk by __call__; per-field lookup is unused.
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        import yaml

        try:
            data = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid YAML config {self._path}: {exc}") from exc
        if not isinstance(data, dict):
            raise TypeError(f"Config {self._path} must be a mapping at the top level")

        values: dict[str, Any] = {}
        for field_name, keys in YAML_FIELDS.items():
            node: Any = data
            for key in keys:
                node = node.get(key) if isinstance(node, dict) else None
                if node is None:
                    break
            if node is not None:
                values[field_name] = node
        return values


class Settings(BaseSettings):
    """All runtime settings. Values come from env or a local ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Later sources have lower priority: env > .env > config.yaml > defaults.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlProjectSettingsSource(settings_cls),
            file_secret_settings,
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
    prompts_dir: Path = Field(default=Path("app/prompts"))

    # --- Agent ---
    router_mode: str = Field(default="deterministic")  # deterministic | llm

    # --- Backends (этап 2): сменные реализации за фасадом (§2.1, §2.9) ---
    index_backend: str = Field(default="faiss")  # faiss | clickhouse
    trace_backend: str = Field(default="jsonl")  # jsonl | langfuse | both | null
    trace_path: Path = Field(default=Path("data/traces/traces.jsonl"))

    # Langfuse self-hosted (используется только при TRACE_BACKEND=langfuse|both)
    langfuse_host: str = Field(default="http://localhost:3000")
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")

    # --- Cost (§2.5): fixed FX rate, tariffs live in app/cost.py ---
    cost_usd_rub_rate: float = Field(default=80.0)

    # --- Config file (YAML defaults; env/.env has higher priority) ---
    config_file: Path = Field(default=Path("config.yaml"))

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
