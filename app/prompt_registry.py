"""Prompt registry: versioned prompt files + manifest + configuration hash.

Prompts live as plain markdown files in ``app/prompts/`` (ТЗ §2.6) and are
declared in ``manifest.json`` with version, date and a one-line change note.
The last entry of a prompt in the manifest is the current version.

``config_hash`` is a sha256 over the effective quality-affecting settings plus
all prompt files and the manifest; it is written into every trace so that an
answer can be traced back to an exact configuration (§2.6, DoD).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings

# Settings that change answer quality. Anything here participates in config_hash.
CONFIG_FIELDS = (
    "llm_provider",
    "llm_model",
    "llm_temperature",
    "embed_model",
    "chunk_size",
    "chunk_overlap",
    "top_k",
    "min_score",
    "router_mode",
    "index_backend",
    "trace_backend",
)


@dataclass(frozen=True)
class Prompt:
    """A resolved prompt version."""

    name: str
    version: str
    text: str
    path: Path
    sha256: str


def _prompts_dir(prompts_dir: Path | None = None) -> Path:
    return Path(prompts_dir) if prompts_dir is not None else get_settings().prompts_dir


def load_manifest(prompts_dir: Path | None = None) -> list[dict]:
    """Return prompt entries from ``manifest.json`` (order preserved)."""
    directory = _prompts_dir(prompts_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Prompt manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("prompts")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Prompt manifest has no 'prompts' entries: {manifest_path}")
    for entry in entries:
        for key in ("name", "version", "file"):
            if key not in entry:
                raise ValueError(f"Prompt manifest entry misses '{key}': {entry!r}")
    return entries


def get_prompt(name: str, version: str | None = None, prompts_dir: Path | None = None) -> Prompt:
    """Resolve a prompt by name (and optional version; default = latest)."""
    directory = _prompts_dir(prompts_dir)
    entries = [e for e in load_manifest(directory) if e["name"] == name]
    if not entries:
        raise KeyError(f"Prompt {name!r} is not declared in {directory / 'manifest.json'}")
    if version is not None:
        entries = [e for e in entries if e["version"] == version]
        if not entries:
            raise KeyError(f"Prompt {name!r} has no version {version!r}")
    entry = entries[-1]
    path = directory / entry["file"]
    if not path.exists():
        raise FileNotFoundError(f"Prompt file declared in manifest is missing: {path}")
    text = path.read_text(encoding="utf-8").rstrip("\n")
    return Prompt(
        name=name,
        version=entry["version"],
        text=text,
        path=path,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def versions(name: str, prompts_dir: Path | None = None) -> list[str]:
    """All declared versions of a prompt, in manifest order."""
    return [e["version"] for e in load_manifest(prompts_dir) if e["name"] == name]


def config_hash() -> str:
    """sha256 over quality-affecting settings + prompt files + manifest."""
    settings = get_settings()
    payload = {field: str(getattr(settings, field)) for field in CONFIG_FIELDS}
    digest = hashlib.sha256()
    digest.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    directory = Path(settings.prompts_dir)
    for path in sorted(directory.glob("*.md")) + sorted(directory.glob("*.json")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()
