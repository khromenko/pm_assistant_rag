"""Load profile for /ask (ТЗ §2.7, DoD п.10).

Deliberately on already-installed dependencies (``requests`` + ``ThreadPoolExecutor``)
so the lock file is not rebuilt for a benchmark.

Sends real requests at a fixed concurrency for a fixed duration and reports
p50/p95/p99, error share and the 429 share separately — a rate-limited run is not
a "successful" run, and silently retrying would hide queuing.

Usage:
    python scripts/load_test.py --concurrency 5 --duration 60
    python scripts/load_test.py --url http://localhost:8000 --concurrency 2 --duration 15
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

QUESTIONS = [
    "Какие открытые риски по проекту?",
    "Кто владелец риска R-01?",
    "Когда стартовал пилот NRT Storage?",
    "Какой SLA по latency зафиксирован у вендора?",
    "Какие зависимости между потоками критичны?",
    "Что изменилось в дорожной карте за последние две недели?",
]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def run(
    url: str,
    concurrency: int,
    duration: float,
    ramp: float,
    timeout: float,
    use_agent: bool = False,
) -> dict:
    latencies: list[float] = []
    statuses: dict[str, int] = {}
    errors: list[str] = []
    lock = threading.Lock()
    stop_at = time.perf_counter() + duration

    def worker(index: int) -> None:
        time.sleep(ramp * index / max(1, concurrency))  # gentle ramp-up
        session = requests.Session()
        while time.perf_counter() < stop_at:
            question = random.choice(QUESTIONS)
            started = time.perf_counter()
            try:
                response = session.post(
                    f"{url.rstrip('/')}/ask",
                    json={"question": question, "use_agent": use_agent},
                    timeout=timeout,
                )
                elapsed = time.perf_counter() - started
                with lock:
                    latencies.append(elapsed)
                    statuses[str(response.status_code)] = statuses.get(str(response.status_code), 0) + 1
                    if response.status_code == 429 and len(errors) < 20:
                        errors.append(f"429: {response.text[:120]}")
            except requests.RequestException as exc:
                with lock:
                    statuses["exception"] = statuses.get("exception", 0) + 1
                    if len(errors) < 20:
                        errors.append(f"{type(exc).__name__}: {exc}"[:200])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    total = len(latencies) + statuses.get("exception", 0)
    ok = statuses.get("200", 0)
    return {
        "url": url,
        "concurrency": concurrency,
        "duration_s": duration,
        "ramp_s": ramp,
        "started_at": started_at,
        "requests": total,
        "ok": ok,
        "error_share": round(1 - ok / total, 4) if total else 0.0,
        "rate_limited": statuses.get("429", 0),
        "statuses": statuses,
        "rps": round(total / duration, 2) if duration else 0.0,
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50) * 1000),
            "p95": round(percentile(latencies, 0.95) * 1000),
            "p99": round(percentile(latencies, 0.99) * 1000),
            "max": round((max(latencies) * 1000) if latencies else 0),
        },
        "sample_errors": errors[:10],
    }


def print_report(result: dict) -> None:
    print("=" * 74)
    print("НАГРУЗОЧНЫЙ ПРОГОН /ask")
    print("=" * 74)
    print(
        f"URL: {result['url']} | конкурентность {result['concurrency']} | "
        f"{result['duration_s']:.0f} c | ramp {result['ramp_s']:.0f} c"
    )
    print(
        f"запросов: {result['requests']} ({result['rps']} rps), успешных: {result['ok']}, "
        f"ошибок: {result['error_share']:.1%}, 429: {result['rate_limited']}"
    )
    latency = result["latency_ms"]
    print(
        f"latency: p50 {latency['p50']} мс | p95 {latency['p95']} мс | "
        f"p99 {latency['p99']} мс | max {latency['max']} мс"
    )
    print(f"коды ответов: {result['statuses']}")
    if result["sample_errors"]:
        print("примеры ошибок:")
        for sample in result["sample_errors"]:
            print(f"  - {sample}")
    print("=" * 74)
    print("Стоимость прогона считается по трейсам: python scripts/cost_report.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load profile for /ask")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Concurrent users (demo profile: 5; full profile: 50)")
    parser.add_argument("--duration", type=float, default=60.0, help="Seconds")
    parser.add_argument("--ramp", type=float, default=5.0, help="Ramp-up seconds")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout")
    parser.add_argument("--agent", action="store_true", help="Hit the agent route (use_agent=true)")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    if args.concurrency > 10:
        print(
            f"ВНИМАНИЕ: {args.concurrency} конкурентных клиентов к живому DeepSeek — "
            "проверьте бюджет и лимиты провайдера (ТЗ: 50x5мин только по согласованию)."
        )

    result = run(
        url=args.url,
        concurrency=args.concurrency,
        duration=args.duration,
        ramp=args.ramp,
        timeout=args.timeout,
        use_agent=args.agent,
    )
    print_report(result)

    out = Path(args.json_out) if args.json_out else (
        Path("data/load") / f"{result['started_at'].replace(':', '').replace('-', '')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результат записан в {out}")


if __name__ == "__main__":
    main()
