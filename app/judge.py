"""LLM-as-judge for answer quality (ТЗ §2.2).

One call per answer with a versioned rubric (``app/prompts/judge_v1.md``):
groundedness 1–5 and relevance yes/no. The judge goes through the same
provider-agnostic layer as the application, so switching provider does not
change the eval harness.

Parsing is strict (JSON only, fenced blocks tolerated) with one retry: a judge we
cannot parse is reported as a judge error, never silently scored as 5 or 0.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.prompt_registry import get_prompt

CONTEXT_LIMIT_CHARS = 6000

_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


class JudgeError(RuntimeError):
    """Judge output cannot be parsed or the judge call failed."""


@dataclass(frozen=True)
class JudgeVerdict:
    groundedness: int
    relevance: bool
    reason: str


def _extract_json(text: str) -> dict:
    candidate = text.strip()
    # tolerate ```json ... ``` fences
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        candidate = candidate[4:] if candidate.lower().startswith("json") else candidate
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        match = _JSON_RE.search(candidate)
        if not match:
            raise
        return json.loads(match.group(0))


def parse_verdict(text: str) -> JudgeVerdict:
    """Parse a judge reply; raises JudgeError on anything unexpected."""
    try:
        payload = _extract_json(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise JudgeError(f"judge reply is not JSON: {text[:200]!r}") from exc

    score = payload.get("groundedness")
    relevance = payload.get("relevance")
    if not isinstance(score, (int, float)) or not 1 <= int(score) <= 5:
        raise JudgeError(f"groundedness must be 1..5, got {score!r}")
    if isinstance(relevance, bool):
        relevance_ok = relevance
    elif isinstance(relevance, str) and relevance.strip().lower() in {"yes", "no"}:
        relevance_ok = relevance.strip().lower() == "yes"
    else:
        raise JudgeError(f"relevance must be yes/no, got {relevance!r}")

    return JudgeVerdict(
        groundedness=int(score),
        relevance=relevance_ok,
        reason=str(payload.get("reason", ""))[:300],
    )


def _build_user_prompt(question: str, context: str, answer: str) -> str:
    return (
        "Вопрос пользователя:\n"
        f"{question}\n\n"
        "Контекст, который видела система:\n"
        f"{context[:CONTEXT_LIMIT_CHARS]}\n\n"
        "Ответ системы:\n"
        f"{answer}\n\n"
        "Верни только JSON по формату из системной инструкции."
    )


def judge_answer(question: str, context: str, answer: str, llm=None) -> JudgeVerdict:
    """Score one answer; retries once if the model returns unparsable text."""
    if llm is None:
        from app.config import get_llm

        llm = get_llm()

    system_prompt = get_prompt("judge").text
    messages = [
        ("system", system_prompt),
        ("human", _build_user_prompt(question, context, answer)),
    ]

    last_error: Exception | None = None
    for _ in range(2):
        try:
            response = llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - provider failure is a judge error
            raise JudgeError(f"judge call failed: {exc}") from exc
        text = getattr(response, "content", str(response))
        try:
            return parse_verdict(text if isinstance(text, str) else str(text))
        except JudgeError as exc:
            last_error = exc
    raise JudgeError(f"judge reply unparsable after retry: {last_error}")
