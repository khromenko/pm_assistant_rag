# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/data/hf_cache

WORKDIR /app

# System deps (faiss-cpu needs libgomp; curl for healthcheck)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps.
# - BuildKit cache mount reuses downloaded wheels across rebuilds (like a local
#   pip/uv cache) WITHOUT adding them to the image size.
# - CPU-only torch is installed FIRST so sentence-transformers does not pull the
#   ~3 GB of NVIDIA CUDA wheels (we run on CPU). Drops image from ~6.8 GB to ~2.x GB.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

# Copy source
COPY app ./app
COPY scripts ./scripts
COPY ui ./ui
COPY data ./data
COPY pyproject.toml ./
# Streamlit читает .streamlit/config.toml из рабочего каталога: без него лог
# вызовов API из ui-контейнера не попадает в stdout.
COPY .streamlit ./.streamlit

EXPOSE 8000 8501

# Default command runs the API; compose overrides for the UI service.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
