"""Streamlit UI for the RAG project assistant.

Talks to the FastAPI service over HTTP (API_URL env, default http://localhost:8000),
so the UI and API can run as separate services/containers.

Run standalone (API must be running):
    uv run streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Make project root importable when launched via `streamlit run ui/streamlit_app.py`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import api_client  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Ассистент руководителя проекта", page_icon="📊", layout="wide")

st.title("📊 Ассистент руководителя проекта")
st.caption(
    "Project Dfast — ответы только по документам, с цитатами. "
    f"Синтетические данные. API: `{API_URL}`"
)

# --- API health check ---
try:
    _health = api_client.health()
except api_client.ApiError as exc:
    st.error(f"API недоступен: {exc}\n\nЗапустите API: `uv run uvicorn app.main:app --port 8000`")
    st.stop()

if not _health.get("index_ready"):
    st.warning(
        "Индекс не готов на стороне API. Постройте его: `uv run python scripts/ingest.py`."
    )


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Источники ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"- **[{s['doc_id']}, {s['section']}]** "
                f"score={s.get('score', 0)} — {s.get('snippet', '')[:160]}..."
            )


def _payload(sources: list[dict]) -> list[dict]:
    return [
        {
            "doc_id": s["doc_id"],
            "section": s["section"],
            "score": s.get("score", 0),
            "snippet": s.get("snippet", ""),
        }
        for s in sources
    ]


# --- Sidebar ---
with st.sidebar:
    st.header("Панель")
    st.markdown(
        "**Примеры вопросов:**\n"
        "- Какие открытые риски и их владельцы?\n"
        "- Что изменилось в дорожной карте?\n"
        "- Какие зависимости сейчас критичны?\n"
        "- Запущен ли пилот NRT Storage?\n"
        "- Какой бюджет на 2027 год? (ловушка → «не знаю»)"
    )
    agent_mode = st.toggle(
        "Агентский режим",
        value=False,
        help="Роутер инструментов (риски / зависимости / статус). Выключено — обычный RAG.",
    )
    top_k = st.slider("Количество источников (top-k)", 1, 8, 4)

    st.divider()
    st.subheader("Недельный статус")
    if st.button("Сгенерировать недельный статус", type="primary", use_container_width=True):
        with st.spinner("Собираю статус из документов..."):
            try:
                resp = api_client.weekly_status()
                st.markdown(resp["report_md"])
                docs = len({s["doc_id"] for s in resp.get("sources", [])})
                st.caption(f"⏱ {resp.get('latency_ms', 0)} мс, документов: {docs}")
                _render_sources(resp.get("sources", []))
            except api_client.ApiError as exc:
                st.error(f"Ошибка генерации статуса: {exc}")

# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tool"):
            st.caption(f"инструмент: {msg['tool']}")
        _render_sources(msg.get("sources", []))

# --- Chat input ---
question = st.chat_input("Задайте вопрос по документам проекта...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ в документах..."):
            try:
                resp = api_client.ask(question, top_k=top_k, use_agent=agent_mode)
                answer_text = resp["answer"]
                if resp.get("dont_know"):
                    st.info(answer_text)
                else:
                    st.markdown(answer_text)
                if resp.get("tool"):
                    st.caption(f"инструмент: {resp['tool']}")
                srcs = _payload(resp.get("sources", []))
                _render_sources(srcs)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": srcs,
                        "tool": resp.get("tool"),
                    }
                )
            except api_client.ApiError as exc:
                st.error(f"Ошибка: {exc}")
