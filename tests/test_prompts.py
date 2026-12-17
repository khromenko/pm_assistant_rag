"""Tests for the versioned prompt registry and config hash (ТЗ §2.6)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from app import prompt_registry
from app.config import Settings
from app.prompt_registry import config_hash, get_prompt, load_manifest, versions

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "app" / "prompts"

CORE_PROMPTS = ("answer", "weekly_status", "agent_router", "judge")


def test_manifest_declares_core_prompts_with_existing_files():
    names = {entry["name"] for entry in load_manifest(PROMPTS_DIR)}
    assert set(CORE_PROMPTS) <= names

    for entry in load_manifest(PROMPTS_DIR):
        path = PROMPTS_DIR / entry["file"]
        assert path.exists(), f"{entry['name']} -> {entry['file']} missing"
        assert entry["version"].startswith("v"), entry
        assert entry["date"] and entry["change"], entry


def test_get_prompt_returns_versioned_text_matching_manifest_file():
    prompt = get_prompt("answer", prompts_dir=PROMPTS_DIR)
    assert prompt.version == "v3"  # latest declared version wins
    assert prompt.name == "answer"
    assert prompt.path.name == "answer_v3.md"
    expected = prompt.path.read_text(encoding="utf-8").rstrip("\n")
    assert prompt.text == expected
    assert prompt.sha256 == hashlib.sha256(expected.encode("utf-8")).hexdigest()


def test_get_prompt_explicit_version_and_unknown_name():
    assert get_prompt("judge", version="v1", prompts_dir=PROMPTS_DIR).name == "judge"
    with pytest.raises(KeyError):
        get_prompt("no_such_prompt", prompts_dir=PROMPTS_DIR)
    with pytest.raises(KeyError):
        get_prompt("answer", version="v999", prompts_dir=PROMPTS_DIR)


def test_missing_prompt_file_is_reported(tmp_path):
    for name in ("manifest.json", "answer_v1.md"):
        shutil.copy(PROMPTS_DIR / name, tmp_path / name)
    (tmp_path / "answer_v1.md").unlink()
    with pytest.raises(FileNotFoundError):
        get_prompt("answer", prompts_dir=tmp_path)


def test_versions_listed_in_manifest_order():
    assert versions("answer", prompts_dir=PROMPTS_DIR) == ["v1", "v2", "v3"]


def test_legacy_module_exports_still_come_from_files():
    """app/prompts.py is a shim: its constants must equal the versioned files."""
    from app import prompts

    assert prompts.ANSWER_SYSTEM_PROMPT == get_prompt("answer", prompts_dir=PROMPTS_DIR).text
    assert prompts.WEEKLY_STATUS_PROMPT == get_prompt(
        "weekly_status", prompts_dir=PROMPTS_DIR
    ).text
    assert prompts.AGENT_SYSTEM_PROMPT == get_prompt(
        "agent_router", prompts_dir=PROMPTS_DIR
    ).text


def test_config_hash_is_64_hex_and_stable():
    first = config_hash()
    assert len(first) == 64
    assert all(c in "0123456789abcdef" for c in first)
    assert config_hash() == first


def test_config_hash_changes_when_prompt_file_changes(tmp_path, monkeypatch):
    for path in PROMPTS_DIR.glob("*"):
        shutil.copy(path, tmp_path / path.name)
    settings = Settings(_env_file=None, prompts_dir=tmp_path)
    monkeypatch.setattr(prompt_registry, "get_settings", lambda: settings)

    before = config_hash()
    (tmp_path / "answer_v1.md").write_text("новый текст промпта\n", encoding="utf-8")
    after = config_hash()

    assert before != after


def test_config_hash_changes_when_quality_setting_changes(tmp_path, monkeypatch):
    settings_a = Settings(_env_file=None, prompts_dir=PROMPTS_DIR, top_k=4)
    settings_b = Settings(_env_file=None, prompts_dir=PROMPTS_DIR, top_k=6)

    monkeypatch.setattr(prompt_registry, "get_settings", lambda: settings_a)
    hash_a = config_hash()
    monkeypatch.setattr(prompt_registry, "get_settings", lambda: settings_b)
    hash_b = config_hash()

    assert hash_a != hash_b


def test_manifest_is_valid_json_with_required_keys():
    data = json.loads((PROMPTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(data["prompts"], list)
    for entry in data["prompts"]:
        assert {"name", "version", "file", "date", "change"} <= set(entry)
