# Runbook — эксплуатация ассистента

Одна страница на каждый инцидент: **симптом → куда смотреть → что делать**.
Все цифры берутся из файлов, не «на глаз»: трейсы `data/traces/traces.jsonl`,
прогоны `data/eval/history/`, нагрузка `data/load/`.

## Быстрые команды

```bash
# 1) трейс конкретного запроса (request_id из заголовка X-Request-ID)
grep '<request_id>' data/traces/traces.jsonl | python -m json.tool

# 2) ошибки за всё время
grep '"status": "error"' data/traces/traces.jsonl | wc -l

# 3) качество против baseline (гейт: падение >2 п.п. = провал, exit 1)
python scripts/evaluate.py --baseline data/eval/baseline.json

# 4) стоимость (₽/ответ, ₽/1000 ответов)
python scripts/cost_report.py

# 5) дрейф: одно окно / сравнение двух окон
python scripts/drift_report.py
python scripts/drift_report.py --compare data/traces/window_prev.jsonl

# 6) регресс перед релизом (полный цикл)
pytest -q && python scripts/evaluate.py --baseline data/eval/baseline.json
```

## Инциденты

| Симптом | Куда смотреть | Действие |
|---|---|---|
| Выросла доля «нет данных» | `don_t_know` и `retrieval[0].score` в трейсах; `drift_report.py` по категориям | проверить, что индекс собран по актуальным документам (`python scripts/ingest.py`), сверить версии документов; если доля выросла только в ловушках — это норма |
| p95 выше 10 с | `latency_ms.llm` и `latency_ms.retrieval` в трейсах | если `llm` — провайдер/лимиты (см. ниже), включить резервного провайдера; если `retrieval` > 2 с — перезапустить процесс (первый запрос всегда «холодный»: загрузка e5+индекс, на этом стенде 12 с) |
| Первый запрос после старта ~12 с | `latency_ms.retrieval` первого трейса | это cold start (e5 + FAISS), не регресс; прогревать `/ask` после деплоя |
| Качество упало без наших изменений | `model.name`, `ts`, `prompt_version`, `config_hash` в трейсах | сравнить `config_hash` с baseline-прогоном; прогнать `evaluate.py --baseline`; при подтверждённой регрессии откатить промпт/модель на предыдущую версию |
| 429 / лимиты провайдера | `status` и `error` в трейсах; `scripts/load_test.py` считает `rate_limited` отдельно | снизить конкурентность, не увеличивать ретраи. Резервный провайдер предусмотрен кодом (`LLM_FALLBACK_PROVIDERS`), но **не настроен**: используется только DeepSeek |
| Провайдер недоступен | `/ask` → 502 с `X-Request-ID`, трейс `status=error` | проверить ключ и сеть DeepSeek. Fallback-цепочка в трейсе (`meta.provider_used` / `fallbacks_used`) есть, но резервных провайдеров в конфиге нет |
| Пустой или битый индекс | `/health` → `index_ready=false`, `/ask` → 503 | `python scripts/ingest.py`; проверить `INDEX_PATH` (или ClickHouse: `INDEX_BACKEND=clickhouse`) |
| Цитаты невалидны / ответ заменён на «Не удалось подтвердить…» | `guardrails` в трейсе (`citation_missing`), `invalid_citations` в прогонах evals | переиндексировать; проверить разбиение на секции (`app/corpus.py`), не разошлись ли названия разделов с корпусом |
| Ответ не от источника, а «по знаниям модели» | `guardrails`, `citations` в трейсе | проверить, что сработал `citation_missing`; при массовых случаях — смотреть промпт (`answer_v3`) и контекст (`injection_sanitized`) |
| Вопрос вне домена answered как факт | `meta.top_score`, `meta.domain_threshold` | порог `limits.domain_min_score` на этом корпусе домен не разделяет (top1 вне домена 0.78 против 0.86) — смотреть не порог, а цитаты; при необходимости ужесточить промпт отдельным экспериментом с прогоном evals |
| Рост стоимости | `scripts/cost_report.py`, `tokens` в трейсах | проверить `llm.max_tokens` и длину ответов; тарифы и курс — в `app/cost.py` и `config.yaml` |

## Релиз (порядок обязателен)

1. Изменение промпта/конфига/кода → `pytest -q`.
2. `python scripts/evaluate.py --baseline data/eval/baseline.json` → гейт должен быть OK.
3. Если менялся чанкинг или корпус → `python scripts/ingest.py` (и пересобрать ClickHouse, если он включён).
4. Запись в `CHANGELOG.md`: что, зачем, метрики до/после (из файлов прогонов).
5. Тег версии в git — только по согласованию.

Откат: промпт — вернуть предыдущую версию в `app/prompts/manifest.json` (файлы старых версий не удаляются);
конфиг — вернуть `config.yaml` и перезапустить; индекс — переиндексация из текущего корпуса.

## ClickHouse без Docker (когда `docker pull` недоступен)

Сеть Docker Desktop может не пустить образы (`EOF` на `auth.docker.io`), при этом WSL сеть
имеет. ClickHouse тогда поднимается нативным бинарником — так и проверялся паритет бэкендов:

```bash
mkdir -p ~/.local/clickhouse && cd ~/.local/clickhouse
curl -s https://clickhouse.com/ | sh                      # кладёт ./clickhouse
mkdir -p /tmp/ch_data /tmp/ch_logs
./clickhouse server -- --path=/tmp/ch_data/ --http_port=8123 --tcp_port=9000 \
  --listen_host=127.0.0.1 --logger.log=/tmp/ch_logs/server.log &
curl -s http://localhost:8123/ping                        # ждём "Ok."

cd <repo>
HF_OFFLINE=true INDEX_BACKEND=clickhouse CLICKHOUSE_URL=http://localhost:8123 \
  python scripts/ingest.py                                # 55 чанков в rag_chunks
python scripts/index_parity.py --json-out data/index_parity.json
python scripts/cost_report.py   # (не относится к CH, просто проверка, что API жив)
```

Ожидаемый результат паритета: `hit@4` совпадает с FAISS, `top-1` совпадает на 100% вопросов,
расхождение score ≈ 0. Данные лежат в `/tmp/ch_data` — это временный стенд, не хранилище:
после перезагрузки переиндексировать. Для постоянной работы — compose-профиль `observability`
в `docker-compose.yml`.

## Что НЕ делать

- Не подкручивать порог/промпт, чтобы «пройти гейт» без записи в CHANGELOG и прогона evals.
- Не ретраить 429 молча — это маскирует перегрузку.
- Не писать в трейс тексты документов и ПДн: только `doc_id`/`section`/`score`/`chunk_id`, тексты маскируются (`app/pii.py`).
