"""PII / secret masking for traces.

Traces must never turn into a leak: the question and the answer are masked
before they are written (ТЗ §2.4). Document bodies are never logged at all —
only ``doc_id`` / ``section`` / ``score`` / ``chunk_id``.
"""
from __future__ import annotations

import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(
    r"(?<!\d)(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"
)
_TOKEN = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|ghs|ghu|AKIA|xox[abp])[-_A-Za-z0-9]{8,}\b"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
)

MASKS = (
    (_EMAIL, "[REDACTED:email]"),
    (_PHONE, "[REDACTED:phone]"),
    (_TOKEN, "[REDACTED:token]"),
)


def mask_text(text: str | None) -> str:
    """Replace e-mails, phone numbers and token-like strings with placeholders."""
    if not text:
        return "" if text is None else text
    masked = text
    for pattern, placeholder in MASKS:
        masked = pattern.sub(placeholder, masked)
    return masked
