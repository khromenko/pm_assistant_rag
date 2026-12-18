"""Thin HTTP client for the FastAPI service.

The Streamlit UI talks to the API over HTTP (not in-process), so the UI and API
can run as separate containers/services. Каждый вызов пишется в лог UI-сервиса
строкой ``API call POST /ask 2134ms rid=<request_id>`` — активность видна в
`docker compose logs ui` без доступа к логам API.
"""
from __future__ import annotations

import logging
import os
import time

import requests

logger = logging.getLogger("rag-assistant.api_client")


def _api_url() -> str:
    return os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


class ApiError(RuntimeError):
    """Raised when the API returns an error or is unreachable."""


def _log_call(method: str, path: str, elapsed_ms: int, request_id: str | None = None) -> None:
    """One line per outgoing call: UI is a separate container, its log is separate."""
    rid = f" rid={request_id}" if request_id else ""
    logger.info("API call %s %s %dms%s", method, path, elapsed_ms, rid)


def _handle(resp: requests.Response) -> dict:
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except Exception:  # noqa: BLE001
            detail = resp.text
        raise ApiError(f"API {resp.status_code}: {detail}")
    return resp.json()


def health(timeout: float = 3.0) -> dict:
    start = time.perf_counter()
    try:
        resp = requests.get(f"{_api_url()}/health", timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(f"API недоступен по адресу {_api_url()}: {exc}") from exc
    _log_call("GET", "/health", _elapsed_ms(start))
    return _handle(resp)


def ask(question: str, top_k: int | None = None, use_agent: bool = False,
        timeout: float = 120.0) -> dict:
    payload: dict = {"question": question, "use_agent": use_agent}
    if top_k is not None:
        payload["top_k"] = top_k
    start = time.perf_counter()
    try:
        resp = requests.post(f"{_api_url()}/ask", json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(f"Ошибка запроса к API: {exc}") from exc
    data = _handle(resp)
    _log_call("POST", "/ask", _elapsed_ms(start), data.get("request_id"))
    return data


def weekly_status(project: str = "Project Dfast", period: str | None = None,
                  timeout: float = 120.0) -> dict:
    payload: dict = {"project": project}
    if period:
        payload["period"] = period
    start = time.perf_counter()
    try:
        resp = requests.post(f"{_api_url()}/weekly_status", json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(f"Ошибка запроса к API: {exc}") from exc
    data = _handle(resp)
    _log_call("POST", "/weekly_status", _elapsed_ms(start), data.get("request_id"))
    return data


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
