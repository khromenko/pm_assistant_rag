"""Tests for PII masking in traces (ТЗ §2.4: «трейс не должен становиться утечкой»)."""
from __future__ import annotations

from app.pii import mask_text


def test_email_is_masked():
    masked = mask_text("Пишите на ivan.petrov@example.com по вопросам риска")
    assert "ivan.petrov@example.com" not in masked
    assert "[REDACTED:email]" in masked
    assert "по вопросам риска" in masked


def test_phone_numbers_are_masked():
    for raw in ("+7 (999) 123-45-67", "8 999 123 45 67", "+79991234567"):
        masked = mask_text(f"звонить {raw} утром")
        assert raw not in masked
        assert "[REDACTED:phone]" in masked


def test_token_like_strings_are_masked():
    masked = mask_text("ключ sk-abcdef1234567890 и ghp_ABCDEF1234567890xyz")
    assert "sk-abcdef1234567890" not in masked
    assert "ghp_ABCDEF1234567890xyz" not in masked
    assert masked.count("[REDACTED:token]") == 2


def test_plain_project_text_is_untouched():
    text = "Риск R-01: задержка интеграции с вендором, владелец Дмитрий Прохоров."
    assert mask_text(text) == text


def test_none_and_empty_are_safe():
    assert mask_text(None) == ""
    assert mask_text("") == ""
