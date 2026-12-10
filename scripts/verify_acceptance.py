"""One-command acceptance check for DoD §3 (ТЗ «Описание задачи - Этап 2.md»).

Проверяет не «на слово», а прогоном: структуру golden, схему трейса, версии промптов,
retrieval-метрику, отчёты дрейфа и стоимости, регресс-гейт (в режиме --full).

Usage:
    python scripts/verify_acceptance.py            # быстрые проверки, без LLM-вызовов
    python scripts/verify_acceptance.py --full     # + evaluate против baseline (тратит ~5 ₽)
    python scripts/verify_acceptance.py --json-out data/acceptance.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
GOLDEN = ROOT / "data" / "golden_questions.json"
TRACES_EXAMPLE = ROOT / "docs" / "traces_example.jsonl"
BASELINE = ROOT / "data" / "eval" / "baseline.json"
TRACES = ROOT / "data" / "traces" / "traces.jsonl"

REQUIRED_TRACE_FIELDS = {
    "request_id", "ts", "question", "route", "retrieval", "prompt_version",
    "config_hash", "model", "answer", "citations", "don_t_know", "latency_ms",
    "tokens", "cost_rub", "status",
}
EXPECTED_CATEGORIES = {
    "fact": 6, "multi_doc": 6, "versions": 5,
    "trap": 6, "out_of_domain": 4, "numbers_owners": 3,
}


def _run(args: list[str], timeout: int = 600) -> tuple[int, str]:
    proc = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, timeout=timeout
    )
    return proc.returncode, proc.stdout + proc.stderr


def check_golden() -> tuple[bool, str]:
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for item in data:
        counts[item.get("category", "?")] = counts.get(item.get("category", "?"), 0) + 1
    ok = len(data) == 30 and counts == EXPECTED_CATEGORIES
    return ok, f"{len(data)} вопросов, категории {counts}"


def check_trace_schema() -> tuple[bool, str]:
    lines = [line for line in TRACES_EXAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return False, "docs/traces_example.jsonl пуст"
    row = json.loads(lines[0])
    missing = REQUIRED_TRACE_FIELDS - set(row)
    return (not missing), f"полей нет: {sorted(missing)}" if missing else f"{len(lines)} примера, все поля на месте"


def check_prompts() -> tuple[bool, str]:
    from app.prompt_registry import get_prompt, versions

    latest = get_prompt("answer").version
    declared = versions("answer")
    ok = latest in declared and latest.startswith("v")
    return ok, f"answer: {declared}, используется {latest}"


def check_tests() -> tuple[bool, str]:
    # -o addopts= снимает тихий режим из pyproject, чтобы получить строку-итог
    code, output = _run(
        [PY, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:warnings"], timeout=600
    )
    summary = [
        line.strip() for line in output.splitlines()
        if ("passed" in line or "failed" in line or "error" in line) and "warning" not in line
    ]
    return code == 0, summary[-1] if summary else output.strip().splitlines()[-1][:200]


def check_retrieval() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "retrieval.json"
        code, output = _run(
            [PY, "scripts/evaluate.py", "--retrieval-only", "--no-save", "--json-out", str(out)],
            timeout=600,
        )
        if code != 0 or not out.exists():
            return False, output.strip()[-400:]
        metrics = json.loads(out.read_text(encoding="utf-8"))
        hit = metrics["retrieval_hit_rate"]
        return hit >= 0.95, f"hit@{metrics.get('n_questions')}: {hit:.2%} (цель ≥95%)"


def check_drift() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "drift.json"
        source = TRACES if TRACES.exists() else TRACES_EXAMPLE
        code, output = _run(
            [PY, "scripts/drift_report.py", "--traces", str(source), "--json-out", str(out)],
            timeout=300,
        )
        if code != 0 or not out.exists():
            return False, output[-300:]
        report = json.loads(out.read_text(encoding="utf-8"))
        window = report.get("window") or {}
        return window.get("requests", 0) > 0, (
            f"запросов {window.get('requests')}, top1 p50 {window.get('top1_p50')}, "
            f"dk {window.get('don_t_know_share')}"
        )


def check_cost() -> tuple[bool, str]:
    if not TRACES.exists():
        return True, "пропуск: нет data/traces/traces.jsonl (нужен хотя бы один запрос)"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cost.json"
        code, output = _run(
            [PY, "scripts/cost_report.py", "--traces", str(TRACES), "--json-out", str(out)],
            timeout=120,
        )
        if code != 0 or not out.exists():
            return False, output[-300:]
        report = json.loads(out.read_text(encoding="utf-8"))
        providers = ", ".join(
            f"{p['provider']}/{p['model']}: {p['cost_rub_per_1000_answers']} ₽/1000"
            for p in report["providers"]
        )
        return bool(report["providers"]), providers or "нет ответов с LLM"


def check_gate() -> tuple[bool, str]:
    code, output = _run(
        [PY, "scripts/evaluate.py", "--baseline", str(BASELINE), "--no-save"],
        timeout=1800,
    )
    return code == 0, "РЕГРЕСС-ГЕЙТ: OK" if code == 0 else output[-400:]


CHECKS_FAST = [
    ("golden 30 по категориям", check_golden),
    ("схема трейса", check_trace_schema),
    ("версии промптов", check_prompts),
    ("pytest", check_tests),
    ("retrieval hit@k", check_retrieval),
    ("drift_report", check_drift),
    ("cost_report", check_cost),
]
CHECKS_FULL = [("регресс-гейт (evaluate --baseline)", check_gate)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Acceptance check for DoD §3")
    parser.add_argument("--full", action="store_true",
                        help="Добавить evaluate против baseline (LLM-вызовы, ~5 ₽)")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    checks = CHECKS_FAST + (CHECKS_FULL if args.full else [])
    results = []
    print("=" * 78)
    print("ПРИЁМКА DoD §3 — прогон, а не «на слово»")
    print("=" * 78)
    for name, func in checks:
        try:
            ok, detail = func()
        except Exception as exc:  # noqa: BLE001 - отчёт проверки не должен падать
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        mark = "✓" if ok else "✗"
        print(f"  {mark} {name:<34} {detail}")
        results.append({"check": name, "ok": ok, "detail": detail})

    failed = [r for r in results if not r["ok"]]
    print("-" * 78)
    print(f"итог: {len(results) - len(failed)}/{len(results)} проверок пройдено")
    if not args.full:
        print("(режим --full добавляет регресс-гейт: evaluate против baseline, ~5 ₽)")
    print("=" * 78)

    if args.json_out:
        payload = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "full": args.full,
            "checks": results,
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Результат записан в {args.json_out}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
