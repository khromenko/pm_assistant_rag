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

### P1. Конфиг и версионирование промптов (2026-12-10)

**Изменено**
- `config.yaml` — единая точка настроек качества: модель, температура, top-k, `MIN_SCORE`,
  чанкинг, пути, бэкенды индекса/трейсов, режим роутера. Приоритет источников:
  env / `.env` > `config.yaml` > дефолты кода (`app/config.py`, custom settings source).
- `app/prompts/`: `answer_v1.md`, `weekly_status_v1.md`, `agent_router_v1.md`, `judge_v1.md`
  + `manifest.json` (версия, дата, изменение). Тексты этапа 1 перенесены **дословно** —
  сверено с `git show HEAD:app/prompts.py` посимвольно (655/460/279 символов совпали).
- `app/prompt_registry.py`: `get_prompt()` / `versions()` / `load_manifest()` / `config_hash()`
  (sha256 по настройкам качества + файлам промптов + манифесту; пишется в трейс).
- `app/prompts.py` — шим: прежний import surface сохранён, тексты читаются из файлов.
- `judge_v1.md` — промпт судьи (рубрика groundedness 1–5, relevance yes/no) для P5.
- `pyyaml` объявлен явной зависимостью (был транзитивно); `uv.lock` +2 строки.
- `.env.example`: варианты `HF_HOME` для Windows/WSL, `CONFIG_FILE`.

**Прогоны (факт)**
- `pytest -q` → 32 passed (16 прежних + 16 новых: `test_prompts.py` 10, `test_config_yaml.py` 6).
- `scripts/evaluate.py` до и после миграции: hit 100%, don't-know 100%, citation 80% —
  совпадает с P0 (миграция промптов поведение не изменила).
  Файл: `data/eval/p1_after_prompt_migration_10q.json`. p50 2360 → 1634 мс — разброс провайдера.
- `test_repo_config_does_not_change_behaviour` фиксирует, что `config.yaml` повторяет дефолты
  этапа 1; расхождение = осознанная смена baseline, а не тихий дрейф.

**Заметки**
- Промпты лежат в `app/prompts/` (каталог) рядом с шимом `app/prompts.py`: Python резолвит
  модуль по файлу, каталог без `__init__.py` остаётся данными. Добавлять `__init__.py` сюда нельзя.
- DoD §3 п.9 (промпты в `app/prompts/` + manifest, версия в трейсе) закрыт наполовину:
  файлы и манифест есть, запись версии в трейс — в P2.

