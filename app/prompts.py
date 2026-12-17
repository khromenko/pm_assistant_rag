"""Backwards-compatible prompt accessors.

Prompt texts live in ``app/prompts/*.md`` and are versioned through
``app/prompts/manifest.json`` (see ``app/prompt_registry.py``). This module keeps
the import surface used by ``app/rag.py`` / ``app/agent.py`` and the tests, so the
migration from hardcoded strings to files stays behaviour-preserving.

Rule: a change to a prompt file **or** to a ``build_*_user_prompt`` template is a
prompt change — it needs a new manifest version, an evals run against baseline and
a CHANGELOG entry (ТЗ §2.6).
"""
from __future__ import annotations

from app.prompt_registry import get_prompt

DONT_KNOW = "В документах нет ответа на этот вопрос"

ANSWER_SYSTEM_PROMPT = get_prompt("answer").text
WEEKLY_STATUS_PROMPT = get_prompt("weekly_status").text
AGENT_SYSTEM_PROMPT = get_prompt("agent_router").text


def build_answer_user_prompt(context: str, question: str) -> str:
    return (
        "Контекст (фрагменты документов):\n"
        f"{context}\n\n"
        f"Вопрос: {question}\n\n"
        "Ответь только по контексту и укажи источники в формате [doc_id, section], "
        "где section — точное название секции из контекста."
    )


def build_weekly_status_user_prompt(context: str) -> str:
    return (
        "Контекст (фрагменты документов проекта):\n"
        f"{context}\n\n"
        "Сформируй недельный статус по структуре из системной инструкции. "
        "В каждой ссылке [doc_id, section] указывай точное название секции из контекста."
    )
