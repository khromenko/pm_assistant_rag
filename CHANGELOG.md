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

### P2. Трейсинг с фасадом и request_id (2026-12-10)

**Изменено**
- `app/tracing/`: `events.py` (схема `TraceEvent` из §2.1 + `build_event`), `backends.py`
  (`JsonlTracer`, `LangfuseTracer`, `MultiTracer`, `NullTracer`), фасад `get_tracer`/`emit`
  с выбором по `TRACE_BACKEND` = `jsonl` (по умолчанию) | `langfuse` | `both` | `null`.
- `app/pii.py`: маскирование email / телефонов / токен-подобных строк **до** записи в трейс.
- `app/rag.py`: трейс на каждый вызов `answer_question` — успех, отказ по `min_score`,
  пустой retrieval, ошибка LLM (`status=error`); латентность по фазам (retrieval/llm/total),
  токены из `usage_metadata`, цитаты, `prompt_version`, `config_hash`. Тексты документов
  в трейс не попадают — только `doc_id`/`section`/`score`/`chunk_id`.
- `app/agent.py`: трейсы для `get_open_risks`, `get_dependencies`, `generate_weekly_status`
  (включая деградацию «меньше 3 документов» с guardrail-пометкой); в трейс пишется реальный
  вопрос пользователя, а не синтетическая метка «открытые риски (project=…)».
- `app/main.py`: `X-Request-ID` в успешных ответах и в заголовках 502/503, `request_id`
  в теле `/ask` и `/weekly_status`; исправлен `latency_ms=0` в агентском режиме.
- `tests/conftest.py`: тестовая изоляция — `TRACE_BACKEND=null`, сброс кэшей настроек/трейсера,
  чтобы юнит-тесты не писали реальные трейсы.

**Прогоны (факт)**
- `pytest -q` → 51 passed (P0: 16 → P1: +16 → P2: +19: tracing 14, pii 5).
- Живой uvicorn (`:8100`), DeepSeek:
  - `/ask` тёплый: 2.09–2.24 с (retrieval 22–28 мс, llm 2.1–2.2 с), 846 prompt / 360–415 completion токенов;
  - `/ask` в агентском режиме (риски, детерминированный парсинг): 4.6 мс;
  - `/weekly_status`: 6.85 с, 3085 prompt / 1864 completion токенов;
  - заголовок `X-Request-ID` совпадает с `request_id` в теле ответа;
  - в `data/traces/traces.jsonl` 7 трейсов, `status=ok`, поля по схеме §2.1.
- Холодный первый запрос: 12.2 с (retrieval 10.6 с — загрузка e5 + FAISS), тёплый — 2.2 с.
  Зафиксировано для runbook/README (P10), это не регресс, а cold start.
- `docs/traces_example.jsonl` — 2 реальных обезличенных трейса в git; рабочий `data/traces/`
  в `.gitignore` (нагрузочные трейсы — десятки МБ, в репозиторий не идут).

**Заметки**
- `cost_rub` пока `null`: стоимость считается в P3 (`app/cost.py`).
- Langfuse-адаптер проверен тестом с инъекцией фейкового клиента (включая «сервис недоступен
  → warning, запрос не падает»); живой Langfuse — отдельным шагом после локального исполнения,
  как договорились.
- DoD §3 п.1 закрыт частично (нет `cost_rub`), п.2 (`request_id` клиенту) — закрыт.

### P3. Стоимость ответа (2026-12-10)

**Изменено**
- `app/cost.py`: таблица тарифов с датой проверки и ссылкой на прайс (`DEEPSEEK_PRICING_URL`),
  `cost_usd` / `cost_rub` / `cost_rub_or_none`; курс USD→₽ — `cost.usd_rub_rate` в `config.yaml`
  (по умолчанию 80.0), а не живой фид.
- `build_event` считает `cost_rub` автоматически, когда в трейсе есть токены; для детерминированных
  инструментов (0 токенов) остаётся `null`, а не нуль.
- `scripts/cost_report.py`: агрегирует трейсы → ₽/ответ, ₽/1000 ответов, распределение по
  провайдерам, доля в затратах; `--json-out`.
- Неизвестный провайдер/модель → `UnknownTariffError` (никаких «0 ₽ по умолчанию»).

**Тарифы и допущения**
- DeepSeek `deepseek-chat` (legacy alias, обслуживается flash-моделью): $0.30 / 1M вход,
  $1.20 / 1M выход — **cache miss + peak hours**, то есть верхняя граница: трейсы не различают
  cache hit, реальный счёт может быть только ниже. Источник и дата — в `app/cost.py`.
- Ollama (локально): 0 ₽ за API-биллинг; электричество/GPU-время не считаем, оговорено в README.

**Прогоны (факт)**
- 3 вопроса + недельный статус на DeepSeek → 4 ответа, 5283 входных / 2251 выходных токенов,
  0.0857 ₽ за ответ, **85.72 ₽ за 1000 ответов**, 0.3429 ₽ за прогон
  (`data/cost_report_sample.json`).
- `pytest -q` → 59 passed (+8 тестов стоимости, включая проекцию ₽/1000 и отсутствие тарифа).
- DoD §3 п.1 (трейс с `cost_rub`) закрыт; п.8 — механизм и один измеренный провайдер,
  таблица трёх провайдеров упирается в отсутствие ключей OpenAI/GigaChat и недоступность
  Ollama из WSL (порт 11434 не отвечает: Windows-сервис слушает 127.0.0.1).



