"""Drift report over traces (ТЗ §2.3, DoD п.6).

Windows can be given in three ways:
  1. one trace file, whole file                (single-window report)
  2. one trace file + ``--since/--until``      (single window, time filter)
  3. two windows: ``--traces`` = current, ``--compare`` = previous,
     or one file split by ``--split-at ISO``   («было → стало» table)

Nothing is invented: if a question appears in only one window it is counted as
such, not interpolated. Weekly cadence is a cron concern, not this script's.

Usage:
    python scripts/drift_report.py
    python scripts/drift_report.py --traces data/traces/traces.jsonl --since 2026-12-01T00:00:00Z
    python scripts/drift_report.py --traces new.jsonl --compare old.jsonl --json-out data/drift.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.drift import (  # noqa: E402
    compare_windows,
    filter_window,
    load_golden_categories,
    load_trace_rows,
    summarize_window,
)

GOLDEN_PATH = ROOT / "data" / "golden_questions.json"


def _fmt(value, fmt: str = "{:.3f}") -> str:
    return "—" if value is None else fmt.format(value)


def print_window(title: str, summary: dict) -> None:
    print(f"— {title}: запросов {summary['requests']}, с retrieval {summary['with_retrieval']}")
    print(
        f"    top1 score  p10 {_fmt(summary['top1_p10'])}  p50 {_fmt(summary['top1_p50'])}  "
        f"p90 {_fmt(summary['top1_p90'])}"
    )
    print(
        f"    don't-know {_fmt(summary['don_t_know_share'], '{:.1%}')}   "
        f"низкий score {_fmt(summary['low_score_share'], '{:.1%}')}   "
        f"ошибки {_fmt(summary['error_share'], '{:.1%}')}"
    )
    if summary["routes"]:
        routes = ", ".join(f"{name}={count}" for name, count in summary["routes"].items())
        print(f"    маршруты: {routes}")

    categories = summary["categories"]
    if categories:
        print()
        print(f"    {'категория':<16}{'N':>5}{'dk':>8}{'top1 p50':>10}{'низкий':>9}")
        for name, data in categories.items():
            print(
                f"    {name:<16}{data['n']:>5}{_fmt(data['don_t_know_share'], '{:.0%}'):>8}"
                f"{_fmt(data['top1_p50']):>10}{_fmt(data['low_score_share'], '{:.0%}'):>9}"
            )


def print_diff(diff) -> None:
    print()
    print(
        f"— сравнение: общих вопросов {len(diff.regressions) + len(diff.improvements)}, "
        f"только в старом окне {diff.only_previous}, только в новом {diff.only_current}"
    )
    if diff.regressions:
        print()
        print("    Падения (топ):")
        print(f"    {'вопрос':<52}{'было':>7}{'стало':>7}{'Δscore':>8}{'Δdk':>7}")
        for item in diff.regressions:
            print(
                f"    {item.question:<52}{_fmt(item.prev_top1):>7}{_fmt(item.cur_top1):>7}"
                f"{item.score_drop:>+8.3f}{item.cur_dk - item.prev_dk:>+7.0%}"
            )
    if diff.improvements:
        print()
        print("    Улучшения (топ):")
        for item in diff.improvements:
            print(
                f"    {item.question:<52}{_fmt(item.prev_top1):>7}{_fmt(item.cur_top1):>7}"
                f"{item.score_drop:>+8.3f}{item.cur_dk - item.prev_dk:>+7.0%}"
            )
    if not diff.regressions and not diff.improvements:
        print("    Изменений по общим вопросам нет.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift report over traces")
    parser.add_argument("--traces", default="", help="Current trace file (default: TRACE_PATH)")
    parser.add_argument("--compare", default="", help="Previous window trace file")
    parser.add_argument("--split-at", default="",
                        help="Split one file at ISO timestamp: before = previous window")
    parser.add_argument("--since", default="", help="Window start (ISO, UTC)")
    parser.add_argument("--until", default="", help="Window end (ISO, UTC)")
    parser.add_argument("--top", type=int, default=5, help="Rows in the regression table")
    parser.add_argument("--json-out", default="", help="Write the report as JSON")
    parser.add_argument("--fail-on-score-drop", type=float, default=0.0,
                        help="Exit 1 if any shared question loses more top1 score than this")
    args = parser.parse_args()

    settings = get_settings()
    traces_path = Path(args.traces) if args.traces else Path(settings.trace_path)

    rows, broken = load_trace_rows(traces_path)
    if broken:
        print(f"warning: skipped {broken} broken trace lines", file=sys.stderr)

    categories = load_golden_categories(GOLDEN_PATH)
    min_score = float(settings.min_score)

    previous_rows: list[dict] = []
    current_rows = filter_window(rows, args.since, args.until)
    mode = "single"

    if args.compare:
        previous_rows, broken_prev = load_trace_rows(args.compare)
        if broken_prev:
            print(f"warning: skipped {broken_prev} broken lines in --compare", file=sys.stderr)
        mode = "compare"
    elif args.split_at:
        previous_rows = filter_window(rows, "", args.split_at)
        current_rows = filter_window(rows, args.split_at, "")
        mode = "split"

    print("=" * 78)
    print("ДРЕЙФ КАЧЕСТВА — отчёт по трейсам")
    print("=" * 78)
    print(f"источник: {traces_path}" + (f" (срез: {args.since or '—'} … {args.until or '—'})" if mode == "single" else ""))

    if mode == "single":
        summary = summarize_window(current_rows, min_score, categories)
        print_window("окно", summary)
        report = {"mode": mode, "window": summary}
    else:
        prev_summary = summarize_window(previous_rows, min_score, categories)
        cur_summary = summarize_window(current_rows, min_score, categories)
        diff = compare_windows(previous_rows, current_rows, categories, top_n=args.top)
        print_window("было", prev_summary)
        print()
        print_window("стало", cur_summary)
        print_diff(diff)
        report = {
            "mode": mode,
            "previous": prev_summary,
            "current": cur_summary,
            "regressions": [item.__dict__ | {"score_drop": item.score_drop} for item in diff.regressions],
            "improvements": [item.__dict__ | {"score_drop": item.score_drop} for item in diff.improvements],
            "only_previous": diff.only_previous,
            "only_current": diff.only_current,
        }
        if args.fail_on_score_drop > 0 and diff.regressions:
            worst = diff.regressions[0].score_drop
            if worst > args.fail_on_score_drop:
                print()
                print(f"ДРЕЙФ: ПРОВАЛ — падение top1 {worst:.3f} > {args.fail_on_score_drop}")
                report["failed"] = True

    print("=" * 78)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Отчёт записан в {args.json_out}")

    if report.get("failed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
