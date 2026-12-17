"""Tests for config.yaml layering (env > .env > config.yaml > defaults, ТЗ §2.6)."""
from __future__ import annotations

from pathlib import Path

from app.config import YAML_FIELDS, Settings

REPO_ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_yaml_values_are_applied(tmp_path, monkeypatch):
    cfg = _config(
        tmp_path,
        "rag:\n  top_k: 7\n  min_score: 0.42\nllm:\n  model: demo-model\n"
        "index:\n  backend: clickhouse\n",
    )
    monkeypatch.setenv("CONFIG_FILE", str(cfg))

    settings = Settings(_env_file=None)

    assert settings.top_k == 7
    assert settings.min_score == 0.42
    assert settings.llm_model == "demo-model"
    assert settings.index_backend == "clickhouse"


def test_env_overrides_yaml(tmp_path, monkeypatch):
    cfg = _config(tmp_path, "rag:\n  top_k: 7\n")
    monkeypatch.setenv("CONFIG_FILE", str(cfg))
    monkeypatch.setenv("TOP_K", "2")

    assert Settings(_env_file=None).top_k == 2


def test_missing_config_file_falls_back_to_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "absent.yaml"))

    settings = Settings(_env_file=None)

    assert settings.top_k == 4
    assert settings.min_score == 0.30
    assert settings.index_backend == "faiss"


def test_broken_yaml_fails_loudly(tmp_path, monkeypatch):
    cfg = _config(tmp_path, "rag: [unclosed\n")
    monkeypatch.setenv("CONFIG_FILE", str(cfg))

    try:
        Settings(_env_file=None)
    except ValueError as exc:
        assert "config" in str(exc).lower() or "yaml" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("broken config.yaml must not be silently ignored")


def test_yaml_fields_map_to_real_settings_fields():
    missing = [field for field in YAML_FIELDS if field not in Settings.model_fields]
    assert not missing, f"YAML mapping references unknown settings: {missing}"


def test_repo_config_does_not_change_behaviour(tmp_path, monkeypatch):
    """config.yaml must mirror the stage-1 defaults: migration is behaviour-neutral.

    If this test fails, the YAML migration changed quality-affecting settings and
    the evals baseline is no longer comparable — justify it in CHANGELOG instead
    of editing this assertion quietly.
    """
    monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "absent.yaml"))
    defaults = Settings(_env_file=None)

    monkeypatch.setenv("CONFIG_FILE", str(REPO_ROOT / "config.yaml"))
    from_yaml = Settings(_env_file=None)

    for field in (
        "llm_provider",
        "llm_model",
        "llm_temperature",
        "embed_model",
        "chunk_size",
        "chunk_overlap",
        "top_k",
        "min_score",
        "index_backend",
        "trace_backend",
        "router_mode",
    ):
        assert getattr(from_yaml, field) == getattr(defaults, field), field
