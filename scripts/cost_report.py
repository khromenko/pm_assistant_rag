"""Cost report over traces (ТЗ §2.5, DoD п.8).

Reads trace JSONL and answers the interview question in numbers:
what does 1000 answers cost, and how is spend distributed across providers.

Usage:
    python scripts/cost_report.py
    python scripts/cost_report.py --traces data/traces/traces.jsonl --json-out data/cost_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402


def load_traces(path: Path) -> tuple[list[dict], int]:
    """Return (rows, skipped_broken_lines)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Traces not found: {path}. Run some requests first (or evaluate.py)."
        )
    rows: list[dict] = []
    broken = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            broken += 1
    return rows, broken


def summarize(rows: list[dict]) -> dict:
    buckets: dict[tuple[str, str], dict] = defaultdict(
        lambda: {
            "requests": 0,
            "answers": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_rub": 0.0,
            "costed_answers": 0,
        }
    )
    total_cost = 0.0
    total_answers = 0
    uncosted = 0

    for row in rows:
        model = row.get("model") or {}
        provider = model.get("provider") or "unknown"
        name = model.get("name") or "unknown"
        bucket = buckets[(provider, name)]
        bucket["requests"] += 1

        tokens = row.get("tokens") or {}
        prompt_tokens = int(tokens.get("prompt") or 0)
        completion_tokens = int(tokens.get("completion") or 0)
        if not prompt_tokens and not completion_tokens:
            continue  # deterministic tool call: no LLM spend

        bucket["answers"] += 1
        total_answers += 1
        bucket["prompt_tokens"] += prompt_tokens
        bucket["completion_tokens"] += completion_tokens

        cost = row.get("cost_rub")
        if cost is None:
            uncosted += 1
            continue
        bucket["costed_answers"] += 1
        bucket["cost_rub"] += float(cost)
        total_cost += float(cost)

    providers = []
    for (provider, name), bucket in sorted(buckets.items()):
        answers = bucket["answers"]
        avg = bucket["cost_rub"] / answers if answers else 0.0
        providers.append(
            {
                "provider": provider,
                "model": name,
                "requests": bucket["requests"],
                "answers": answers,
                "prompt_tokens": bucket["prompt_tokens"],
                "completion_tokens": bucket["completion_tokens"],
                "cost_rub_total": round(bucket["cost_rub"], 4),
                "cost_rub_per_answer": round(avg, 6),
                "cost_rub_per_1000_answers": round(avg * 1000, 2),
                "share_of_cost": (
                    round(bucket["cost_rub"] / total_cost, 4) if total_cost else 0.0
                ),
            }
        )

    return {
        "traces": len(rows),
        "answers_with_llm": total_answers,
        "answers_without_tariff": uncosted,
        "cost_rub_total": round(total_cost, 4),
        "providers": providers,
    }


def print_report(result: dict) -> None:
    print("=" * 92)
    print("СТОИМОСТЬ ОТВЕТОВ — по трейсам")
    print("=" * 92)
    print(f"трейсов: {result['traces']}, ответов с LLM: {result['answers_with_llm']}, "
          f"без тарифа: {result['answers_without_tariff']}")
    print()
    header = (
        f"{'provider':<12} {'model':<18} {'отв.':>5} {'in tok':>9} {'out tok':>9} "
        f"{'₽/ответ':>9} {'₽/1000':>10} {'доля':>7}"
    )
    print(header)
    print("-" * len(header))
    for p in result["providers"]:
        print(
            f"{p['provider']:<12} {p['model']:<18} {p['answers']:>5} "
            f"{p['prompt_tokens']:>9} {p['completion_tokens']:>9} "
            f"{p['cost_rub_per_answer']:>9.5f} {p['cost_rub_per_1000_answers']:>10.2f} "
            f"{p['share_of_cost']:>6.1%}"
        )
    print("-" * len(header))
    print(f"итого за прогон: {result['cost_rub_total']:.4f} ₽")
    print("=" * 92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost report over trace JSONL")
    parser.add_argument("--traces", default="", help="Trace file (default: TRACE_PATH)")
    parser.add_argument("--json-out", default="", help="Write summary JSON here")
    args = parser.parse_args()

    path = Path(args.traces) if args.traces else Path(get_settings().trace_path)
    rows, broken = load_traces(path)
    if broken:
        print(f"warning: skipped {broken} broken trace lines", file=sys.stderr)

    result = summarize(rows)
    print_report(result)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Результат записан в {args.json_out}")


if __name__ == "__main__":
    main()
