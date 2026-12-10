"""Shared test isolation.

Unit tests must not write real trace files or leak cached settings between
tests: tracing is switched off with ``TRACE_BACKEND=null`` and the settings/tracer
caches are reset around every test.
"""
from __future__ import annotations

import pytest

from app import tracing
from app.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch):
    monkeypatch.setenv("TRACE_BACKEND", "null")
    get_settings.cache_clear()
    tracing.reset_tracer()
    yield
    get_settings.cache_clear()
    tracing.reset_tracer()
