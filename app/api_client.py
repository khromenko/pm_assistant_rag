"""Thin HTTP client for the FastAPI service.

The Streamlit UI talks to the API over HTTP (not in-process), so the UI and API
can run as separate containers/services.
"""
from __future__ import annotations

import os

import requests


def _api_url() -> str:
    return os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


class ApiError(RuntimeError):
    """Raised when the API returns an error or is unreachable."""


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
    try:
        resp = requests.get(f"{_api_url()}/health", timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(f"API недоступен по адресу {_api_url()}: {exc}") from exc
    return _handle(resp)


def ask(question: str, top_k: int | None = None, use_agent: bool = False,
        timeout: float = 120.0) -> dict:
    payload: dict = {"question": question, "use_agent": use_agent}
    if top_k is not None:
        payload["top_k"] = top_k
    try:
        resp = requests.post(f"{_api_url()}/ask", json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(f"Ошибка запроса к API: {exc}") from exc
    return _handle(resp)


def weekly_status(project: str = "Project Dfast", period: str | None = None,
                  timeout: float = 120.0) -> dict:
    payload: dict = {"project": project}
    if period:
        payload["period"] = period
    try:
        resp = requests.post(f"{_api_url()}/weekly_status", json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(f"Ошибка запроса к API: {exc}") from exc
    return _handle(resp)
