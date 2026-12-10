# CHANGELOG

Формат: версия/этап → что изменено, зачем, метрики до/после (из файлов прогонов).

## Этап 2 — LLMOps

### P0. Окружение и опорный прогон (2026-12-10)

**Изменено**
- `pyproject.toml`: torch добавлен прямым пином `==2.15.0` и переведён на CPU-индекс
  `download.pytorch.org/whl/cpu` через `[tool.uv.sources]`; `uv.lock` пересобран.
  Зачем: дефолтный PyPI-wheel тянул 19 пакетов `nvidia-*`/`cuda-*`/`triton` (несколько ГБ),
  GPU в проекте не используется — эмбеддинги считаются на CPU.
  Состав диффа lock: удалено 19 CUDA-пакетов, изменён только `torch`
  (`2.15.0` → `2.15.0+cpu`), версии остальных 125 пакетов не тронуты.
- `.gitignore`: добавлен `.venv-linux/` (linux-окружение не коммитится).
- `.env` (локально, не в git): `HF_HOME=/mnt/d/AI_tools/huggingface`, чтобы offline-загрузка
  модели работала из неинтерактивного shell (переменная из `~/.bashrc` туда не попадает).

**Прогоны (факт)**
- `uv sync --python 3.12 --extra dev` → `.venv-linux`, Python 3.12.3;
  `torch 2.15.0+cpu`, `torch.cuda.is_available() == False`, пакетов `nvidia*`/`cuda*`/`triton` — 0.
- `pytest -q` → 16 passed.
- `scripts/ingest.py` → `Indexed 55 chunks into faiss_index` (модель e5-small из HF-кэша, offline).
- `scripts/evaluate.py --retrieval-only` → retrieval hit rate 100% (9 retrieval-вопросов).
- `scripts/evaluate.py --json-out data/eval/p0_baseline_10q.json` (DeepSeek) →
  hit 100% (9/9), don't-know 100%, citation accuracy (auto) 80%,
  p50 2360 мс, p95 5753 мс.

**Заметки**
- p50 2360 мс выше эталонных ≈1,5 с из этапа 1 — разница провайдера/сети, не кода;
  фиксируется как есть, опорная точка для сравнения — файл `data/eval/p0_baseline_10q.json`.
- DoD §3: закрыто 0 из 13, P0 — подготовительный шаг (baseline на прежних 10 вопросах).
