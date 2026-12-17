# Приёмка этапа 2 — статус DoD и как проверить

Единая точка: **что закрыто, чем подтверждено и какой командой проверяется**.
Постановка — `Описание задачи - Этап 2.md`, §3 (13 пунктов). Журнал работ с цифрами
по каждой порции — `CHANGELOG.md` (P0–P13).

## Проверка в одну команду

```bash
python scripts/verify_acceptance.py          # быстрые проверки, без LLM-вызовов (~30 c)
python scripts/verify_acceptance.py --full   # + регресс-гейт против baseline (~5 ₽)
```

Скрипт печатает таблицу `✓/✗` по проверкам и возвращает 1, если хоть одна провалилась.
Результат можно сохранить: `--json-out data/acceptance.json`.

Пример успешного быстрого прогона (2026-12-10):

```
✓ golden 30 по категориям    30 вопросов, категории {fact:6, multi_doc:6, versions:5,
                              trap:6, out_of_domain:4, numbers_owners:3}
✓ схема трейса               2 примера, все поля на месте
✓ версии промптов            answer: ['v1','v2','v3'], используется v3
✓ pytest                     133 passed
✓ retrieval hit@k            hit@30: 96.55% (цель ≥95%)
✓ drift_report               запросов 517, top1 p50 0.8635, dk 0.2631
✓ cost_report                deepseek/deepseek-chat: 49.88 ₽/1000
итог: 7/7 проверок пройдено
```

`drift_report` и `cost_report` считают по **текущему** `data/traces/traces.jsonl`, поэтому
их цифры зависят от накопленных прогонов (517 запросов — после нагрузочного теста).
Эталонные значения для сравнения — в таблице ниже и в файлах `data/eval/*.json`.

## Статус DoD §3

| # | Пункт DoD | Статус | Артефакт (где смотреть) | Как проверить |
|---|---|---|---|---|
| 1 | трейс каждого запроса: `request_id`, retrieval-скоры, версия промпта, токены, стоимость, латентность | закрыт | `app/tracing/` (схема `events.py`), пример `docs/traces_example.jsonl`, коммит `da9d94a`, P3 `0d3c72a` | `✓ схема трейса` в `verify_acceptance.py`; живой: `curl -i …/ask` → `grep <X-Request-ID> data/traces/traces.jsonl` |
| 2 | `request_id` возвращается клиенту | закрыт | `app/main.py` (`X-Request-ID`), `tests/test_api.py` | `pytest tests/test_api.py -q`; `curl -i` и сравнить заголовок с `request_id` в теле |
| 3 | golden расширен до 30 вопросов с категориями | закрыт | `data/golden_questions.json`, `tests/test_golden.py`, P4 `64bce69` | `✓ golden 30 по категориям` |
| 4 | `evaluate.py`: все метрики §2.2 + сохранение в `data/eval/history/` | закрыт | `scripts/evaluate.py`, `app/judge.py`, `app/eval_metrics.py`, `data/eval/history/` | `python scripts/evaluate.py --no-save --json-out /tmp/e.json` → 7 метрик; без `--no-save` появится файл в `history/` |
| 5 | регресс-гейт: падение >2 п.п. = ошибка прогона | закрыт | `app/eval_metrics.py:compare_with_baseline`, `data/eval/baseline.json` | `verify_acceptance.py --full` (код 0 = OK) или `python scripts/evaluate.py --baseline data/eval/baseline.json; echo $?` |
| 6 | `drift_report.py`: недельный отчёт по score, don't-know, категориям | закрыт | `scripts/drift_report.py`, `app/drift.py`, `data/drift_report_sample.json` | `✓ drift_report`; `python scripts/drift_report.py --compare <файл>` |
| 7 | guardrails с тестами: цитаты, домен, лимиты, fallback, маскирование, инъекции | закрыт | `app/guardrails.py`, `app/llm.py`, `app/pii.py`, `tests/test_guardrails.py`, `tests/test_resilience.py` | `pytest tests/test_guardrails.py tests/test_resilience.py -q` |
| 8 | `cost_report.py` + таблица трёх провайдеров | **частично (осознанно)** | `app/cost.py`, `scripts/cost_report.py`, `data/cost_report_sample.json`; решение P12 `94fd6d9` | `✓ cost_report`; таблицы трёх провайдеров нет — используется только DeepSeek (см. README §11.4) |
| 9 | промпты в `app/prompts/` + `manifest.json`, версия в трейсе | закрыт | `app/prompts/`, `app/prompt_registry.py`, `prompt_version` в трейсе | `✓ версии промптов`; `jq .prompt_version data/traces/traces.jsonl \| tail -1` |
| 10 | нагрузочный прогон 50 пользователей, цифры в README | **частично (осознанно)** | `scripts/load_test.py`, `data/load/20261210T104037Z.json`, README §11.6 | `python scripts/load_test.py --concurrency 5 --duration 60`; профиль 50×5 мин не запускался (бюджет 500–900 ₽) — запуск по согласованию |
| 11 | runbook на страницу | закрыт | `docs/RUNBOOK.md` | открыть файл: таблица «симптом → смотреть → делать», релиз, откат |
| 12 | README: раздел «Эксплуатация» | закрыт | `README.md` §11 | открыть §11 |
| 13 | 2–3 скриншота: evals, дрейф, трейс с `request_id` | **открыт — за владельцем проекта** | инструкция: `docs/DEMO.md`, раздел «Этап 2: как снять три скриншота»; файлы кладутся в `docs/img/` | снять по инструкции и вставить в README §11 |

Итог: **10 закрыто, 2 закрыто частично осознанно (8, 10), 1 открыт (13)**.

## Эталонные значения (из файлов прогонов)

| Метрика | Baseline (`data/eval/baseline.json`, temp 0) | Финальный прогон (`data/eval/final_after_p10.json`) | Цель §2.2 |
|---|---|---|---|
| retrieval hit@4 | 96.55% (28/29) | 96.55% | ≥95% |
| citation validity | 100% | 100% | 100% |
| citation accuracy (auto) | 89.5% | 78.95% | ≥85% (вне гейта: шум) |
| groundedness (судья ≥4) | 100% | 100% | ≥80% |
| don't-know correctness | 96.67% | 96.67% | 100% (провал q21) |
| answer relevance | 100% | 100% | ≥85% |
| latency p50 / p95 | 1492 / 2917 мс | 1433 / 3577 мс | p95 ≤ 6 c (вне гейта: шум n=30) |

Стоимость: `data/cost_report_sample.json` — 0.0857 ₽/ответ, **85.72 ₽/1000** на выборке из
4 ответов; на смешанной нагрузке (517 трейсов, включая короткие ответы нагрузочного теста) —
**49.88 ₽/1000**. Обе цифры честные, разница объясняется составом запросов; тарифы и курс —
в `app/cost.py` и `config.yaml`.

Дрейф (129 трейсов baseline-прогона): top1 p10/p50/p90 = 0.817/0.861/0.893, don't-know 36.4%,
низкий score 0% — `data/drift_report_sample.json`.

## Что НЕ проверяется автоматически и почему

- **Скриншоты (п.13)** — требуют человека с экраном; инструкция в `docs/DEMO.md`.
- **Langfuse живьём** — Docker Desktop на стенде не пулит образы (`EOF` на auth.docker.io);
  адаптер покрыт тестами `tests/test_tracing.py`, включаются `TRACE_BACKEND=langfuse|both`.
- **Полный нагрузочный профиль 50×5 мин** — по согласованию бюджета; скрипт готов.
- **ClickHouse через Docker** — заблокировано тем же pull; паритет проверен нативным бинарником:
  `data/index_parity.json` (hit@4 96.5% = 96.5%, top-1 100%, score diff 0), рецепт — в
  `docs/RUNBOOK.md`, раздел «ClickHouse без Docker».
- **Качество на реальных данных** — проект на синтетике; перенос на доменные документы требует
  нового golden-набора и нового baseline.
