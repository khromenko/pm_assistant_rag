"""Evaluation harness over the 30-question golden set (ТЗ §2.2, DoD п.4–5).

Metrics (computed, never eyeballed):
- retrieval_hit_rate     — expected doc_id within top-k (k = TOP_K, default 4)
- citation_validity      — share of citations whose doc_id+section exist in the corpus
- citation_accuracy_auto — share of answered rows where every citation is supported
                           by the cited section (term-overlap heuristic)
- groundedness           — share of judged answers with rubric score >= 4
- dont_know_correctness  — traps/out-of-domain refused, answerable questions answered
- answer_relevance       — share of judged answers the judge considers on-topic
- latency p50/p95        — end-to-end, same run

Every run is written to ``data/eval/history/<ts>_<git-sha>.json``. With
``--baseline path.json`` the run becomes a regression gate: a drop of more than
2 п.п. on any key metric (or >25% on p95) exits with code 1.

Usage:
    python scripts/evaluate.py --retrieval-only
    python scripts/evaluate.py                        # full, judge on
    python scripts/evaluate.py --baseline data/eval/baseline.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.eval_metrics import SectionIndex, check_citations, compare_with_baseline  # noqa: E402

GOLDEN_PATH = ROOT / "data" / "golden_questions.json"
HISTORY_DIR = ROOT / "data" / "eval" / "history"

CATEGORY_LABELS = {
    "fact": "факт",
    "multi_doc": "сводные",
    "versions": "версии",
    "trap": "ловушки",
    "out_of_domain": "вне домена",
    "numbers_owners": "числа/владельцы",
}


def load_golden(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _median(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) // 2


def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip() or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def _file_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _config_hash() -> str:
    from app.prompt_registry import config_hash

    try:
        return config_hash()
    except (FileNotFoundError, KeyError, ValueError):
        return ""


def _prompt_versions() -> dict:
    from app.prompt_registry import versions

    try:
        return {
            name: (versions(name) or [""])[-1]
            for name in ("answer", "weekly_status", "judge", "agent_router")
        }
    except (FileNotFoundError, KeyError, ValueError):
        return {}


def run(retrieval_only: bool = False, use_judge: bool = True, limit: int | None = None) -> dict:
    settings = get_settings()
    golden = load_golden(GOLDEN_PATH)
    if limit:
        golden = golden[:limit]

    from scripts.ingest import load_documents

    index = SectionIndex.from_documents(load_documents(settings.docs_path))

    from app.rag import _build_context, _llm_says_dont_know, answer_question, retrieve

    rows: list[dict] = []
    latencies: list[int] = []
    judge_errors = 0

    for item in golden:
        question = item["question"]
        expected_doc = item.get("expected_doc")
        should_dk = bool(item.get("should_say_dont_know"))
        use_tool = item.get("use_tool")

        scored = retrieve(question, top_k=settings.top_k)
        retrieved_ids = [doc.metadata.get("doc_id") for doc, _ in scored]

        row: dict = {
            "id": item["id"],
            "category": item.get("category", "unknown"),
            "question": question,
            "retrieved": retrieved_ids[: settings.top_k],
            "expected_doc": expected_doc,
            "retrieval_hit": (
                None if use_tool else (expected_doc is None or expected_doc in retrieved_ids)
            ),
        }

        if retrieval_only:
            rows.append(row)
            continue

        if use_tool == "generate_weekly_status":
            from app.agent import generate_weekly_status

            started = time.perf_counter()
            weekly = generate_weekly_status()
            latency = int((time.perf_counter() - started) * 1000)
            latencies.append(latency)
            answer = weekly.report_md
            got_dk = "нет данных в документах" in answer.lower()
            row.update({"latency_ms": latency, "tool": use_tool})
        else:
            started = time.perf_counter()
            resp = answer_question(question, top_k=settings.top_k)
            latency = int((time.perf_counter() - started) * 1000)
            latencies.append(latency)
            answer = resp.answer
            got_dk = resp.dont_know or _llm_says_dont_know(answer)
            row["latency_ms"] = latency

        citations = check_citations(answer, index)
        row.update(
            {
                "answer": answer,
                "dont_know": got_dk,
                "dont_know_ok": got_dk == should_dk,
                "citations_total": citations.total,
                "citations_existing": citations.existing,
                "citations_valid": citations.all_valid,
                "citations_supported": citations.all_supported,
                "invalid_citations": citations.invalid,
                "unsupported_citations": citations.unsupported,
            }
        )

        if use_judge and not got_dk and use_tool is None:
            from app.judge import JudgeError, judge_answer

            try:
                verdict = judge_answer(question, _build_context(scored), answer)
                row["judge"] = {
                    "groundedness": verdict.groundedness,
                    "relevance": verdict.relevance,
                    "reason": verdict.reason,
                }
            except JudgeError as exc:
                judge_errors += 1
                row["judge"] = None
                row["judge_error"] = str(exc)

        rows.append(row)

    result = aggregate(rows, latencies, judge_errors)
    result.update(
        {
            "config_hash": _config_hash(),
            "prompt_versions": _prompt_versions(),
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "golden_sha256": _file_sha(GOLDEN_PATH),
            "git_sha": _git_sha(),
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "retrieval_only": retrieval_only,
            "judge_enabled": bool(use_judge and not retrieval_only),
            "rows": rows,
        }
    )
    return result


def aggregate(rows: list[dict], latencies: list[int], judge_errors: int = 0) -> dict:
    """Turn per-question rows into the metric block of the report."""
    retrieval_rows = [r for r in rows if r["retrieval_hit"] is not None]
    hits = sum(1 for r in retrieval_rows if r["retrieval_hit"])

    answered = [r for r in rows if not r.get("dont_know")]
    dk_ok = sum(1 for r in rows if r.get("dont_know_ok"))

    cites_total = sum(r.get("citations_total", 0) for r in answered)
    cites_existing = sum(r.get("citations_existing", 0) for r in answered)
    supported_rows = sum(1 for r in answered if r.get("citations_supported"))

    judged = [r["judge"] for r in answered if r.get("judge")]
    grounded = sum(1 for j in judged if j["groundedness"] >= 4)
    relevant = sum(1 for j in judged if j["relevance"])

    buckets: dict[str, dict] = defaultdict(
        lambda: {
            "n": 0, "retrieval_n": 0, "hits": 0, "dk_ok": 0, "answered": 0,
            "cites_ok": 0, "judged": 0, "grounded": 0, "relevant": 0,
        }
    )
    for row in rows:
        bucket = buckets[row["category"]]
        bucket["n"] += 1
        if row["retrieval_hit"] is not None:
            bucket["retrieval_n"] += 1
            bucket["hits"] += int(bool(row["retrieval_hit"]))
        bucket["dk_ok"] += int(bool(row.get("dont_know_ok")))
        if not row.get("dont_know"):
            bucket["answered"] += 1
            bucket["cites_ok"] += int(bool(row.get("citations_supported")))
            if row.get("judge"):
                bucket["judged"] += 1
                bucket["grounded"] += int(row["judge"]["groundedness"] >= 4)
                bucket["relevant"] += int(bool(row["judge"]["relevance"]))

    categories = {
        name: {
            "n": b["n"],
            "answered": b["answered"],
            "judged": b["judged"],
            "retrieval_hit_rate": _ratio(b["hits"], b["retrieval_n"]),
            "dont_know_correctness": _ratio(b["dk_ok"], b["n"]),
            "citation_accuracy_auto": _ratio(b["cites_ok"], b["answered"]),
            "groundedness": _ratio(b["grounded"], b["judged"]),
            "answer_relevance": _ratio(b["relevant"], b["judged"]),
        }
        for name, b in sorted(buckets.items())
    }

    return {
        "n_questions": len(rows),
        "retrieval_questions": len(retrieval_rows),
        "retrieval_hit_rate": _ratio(hits, len(retrieval_rows)),
        "dont_know_correctness": _ratio(dk_ok, len(rows)),
        "answered_questions": len(answered),
        "citation_validity": _ratio(cites_existing, cites_total),
        "citation_accuracy_auto": _ratio(supported_rows, len(answered)),
        "judged_answers": len(judged),
        "judge_errors": judge_errors,
        "groundedness": _ratio(grounded, len(judged)),
        "answer_relevance": _ratio(relevant, len(judged)),
        "latency_p50_ms": _median(latencies),
        "latency_p95_ms": _p95(latencies),
        "categories": categories,
    }


def recompute_citation_metrics(path: Path) -> dict:
    """Recompute derived metrics from a saved run (answers unchanged).

    Needed when the metric code itself is fixed: re-running the LLM would change
    the answers too, and then the comparison is no longer about the same data.
    """
    from app.eval_metrics import check_citations
    from scripts.ingest import load_documents

    result = json.loads(path.read_text(encoding="utf-8"))
    index = SectionIndex.from_documents(load_documents(get_settings().docs_path))

    for row in result["rows"]:
        # Runs written before the category field existed are still recomputable.
        row.setdefault("category", "unknown")
        if "answer" not in row:
            raise ValueError(
                f"Прогон {path} сохранён без текстов ответов (формат до P5) — "
                "метрики цитат по нему пересчитать нельзя; перезапустите evals."
            )
        if row.get("dont_know"):
            row.update(
                citations_total=0,
                citations_existing=0,
                citations_valid=False,
                citations_supported=False,
                invalid_citations=[],
                unsupported_citations=[],
            )
            continue
        check = check_citations(row.get("answer", ""), index)
        row.update(
            citations_total=check.total,
            citations_existing=check.existing,
            citations_valid=check.all_valid,
            citations_supported=check.all_supported,
            invalid_citations=check.invalid,
            unsupported_citations=check.unsupported,
        )

    latencies = [row["latency_ms"] for row in result["rows"] if row.get("latency_ms")]
    recomputed = aggregate(result["rows"], latencies, int(result.get("judge_errors") or 0))
    for key in (
        "config_hash", "prompt_versions", "provider", "model", "golden_sha256",
        "git_sha", "ts", "retrieval_only", "judge_enabled",
    ):
        if key in result:
            recomputed[key] = result[key]
    recomputed["metrics_recomputed_at"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    recomputed["rows"] = result["rows"]
    return recomputed


def print_report(result: dict) -> None:
    print("=" * 78)
    print("ОЦЕНКА КАЧЕСТВА — golden questions (этап 2)")
    print("=" * 78)
    print(
        f"вопросов: {result['n_questions']}, отвечено: {result.get('answered_questions', '—')}, "
        f"судья: {'да' if result.get('judge_enabled') else 'нет'}, "
        f"config_hash: {str(result.get('config_hash', ''))[:12]}…"
    )
    print()

    def line(name: str, value, fmt: str = "{:.0%}") -> None:
        shown = "—" if value is None else fmt.format(value)
        print(f"  {name:<28} {shown}")

    line("retrieval hit rate", result.get("retrieval_hit_rate"))
    if result.get("retrieval_only"):
        print("  (retrieval-only прогон: цитаты, судья и латентность не измеряются)")
    else:
        line("citation validity", result.get("citation_validity"))
        line("citation accuracy (auto)", result.get("citation_accuracy_auto"))
        line("groundedness (>=4)", result.get("groundedness"))
        line("don't-know correctness", result.get("dont_know_correctness"))
        line("answer relevance", result.get("answer_relevance"))
        line("latency p50", result.get("latency_p50_ms"), "{} мс")
        line("latency p95", result.get("latency_p95_ms"), "{} мс")
        if result.get("judge_errors"):
            print(f"  ВНИМАНИЕ: ошибок судьи: {result['judge_errors']}")

    categories = result.get("categories") or {}
    if categories:
        print()
        header = (
            f"  {'категория':<16}{'N':>4}{'hit':>7}{'dk':>7}{'cit':>7}{'ground':>8}{'rel':>6}"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))
        for name, data in categories.items():
            cit = f"{data['citation_accuracy_auto']:>6.0%}" if data["answered"] else "     —"
            ground = f"{data['groundedness']:>7.0%}" if data["judged"] else "      —"
            rel = f"{data['answer_relevance']:>5.0%}" if data["judged"] else "    —"
            print(
                f"  {CATEGORY_LABELS.get(name, name):<16}{data['n']:>4}"
                f"{data['retrieval_hit_rate']:>7.0%}{data['dont_know_correctness']:>7.0%}"
                f"{cit}{ground}{rel}"
            )

    problem_rows = [r for r in result["rows"] if r.get("dont_know_ok") is False]
    if problem_rows:
        print()
        print("  Провалы don't-know:")
        for row in problem_rows:
            print(f"   - {row['id']}: {row['question'][:64]}")

    print("=" * 78)


def save_history(result: dict, history_dir: Path = HISTORY_DIR) -> Path:
    history_dir.mkdir(parents=True, exist_ok=True)
    stamp = result["ts"].replace(":", "").replace("-", "")
    path = history_dir / f"{stamp}_{result.get('git_sha', 'nogit')}.json"
    suffix = 2
    while path.exists():
        path = history_dir / f"{stamp}_{result.get('git_sha', 'nogit')}-{suffix}.json"
        suffix += 1
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG quality on the golden set")
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Only retrieval hit rate; no LLM calls, no cost.",
    )
    parser.add_argument(
        "--no-judge", action="store_true",
        help="Skip LLM-as-judge metrics (cheaper run).",
    )
    parser.add_argument("--json-out", default="", help="Write the full JSON result here.")
    parser.add_argument(
        "--no-save", action="store_true",
        help="Do not write the run into data/eval/history/.",
    )
    parser.add_argument(
        "--baseline", default="", help="Baseline JSON; enables the regression gate.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N questions.")
    parser.add_argument(
        "--strict-citation", action="store_true",
        help="Также гейтить citation accuracy (auto). Внимание: термовый оверлап "
             "шумит ±16 п.п. на n=19 — включать только для сравнения с повторами.",
    )
    parser.add_argument(
        "--latency-gate", action="store_true",
        help="Also gate p95 latency. Off by default on 30 questions: sample noise "
             "(2773 vs 4136 ms on identical code) exceeds the 25%% tolerance.",
    )
    parser.add_argument(
        "--recompute-from", default="",
        help="Recompute derived metrics of a saved run (no LLM calls); needs --json-out.",
    )
    args = parser.parse_args()

    if args.recompute_from:
        if not args.json_out:
            parser.error("--recompute-from требует --json-out (чтобы не перезаписать исходник)")
        result = recompute_citation_metrics(Path(args.recompute_from))
        print_report(result)
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Пересчитанный результат записан в {args.json_out}")
        return

    result = run(
        retrieval_only=args.retrieval_only,
        use_judge=not args.no_judge,
        limit=args.limit or None,
    )
    print_report(result)

    if not args.no_save:
        path = save_history(result)
        print(f"Прогон сохранён: {path.relative_to(ROOT)}")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Результат записан в {args.json_out}")

    if args.baseline:
        from app.eval_metrics import load_baseline

        baseline = load_baseline(args.baseline)
        if result.get("retrieval_only") and baseline.get("groundedness") is not None:
            print()
            print(
                "РЕГРЕСС-ГЕЙТ: НЕ ВЫПОЛНЕН — retrieval-only прогон нельзя сравнивать "
                "с полным baseline (нет groundedness/relevance/citation-метрик)."
            )
            sys.exit(2)
        problems = compare_with_baseline(
            result, baseline,
            check_latency=args.latency_gate,
            strict_citation=args.strict_citation,
        )
        if problems:
            print()
            print("РЕГРЕСС-ГЕЙТ: ПРОВАЛ")
            for problem in problems:
                print(f"  - {problem.describe()}")
            sys.exit(1)
        print()
        print(
            "РЕГРЕСС-ГЕЙТ: OK "
            f"(baseline {args.baseline}, допуск 2 п.п."
            + (", p95 +25%)" if args.latency_gate else "; латентность не гейтится — шум выборки 30)")
        )


if __name__ == "__main__":
    main()
