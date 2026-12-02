"""Evaluation harness over golden questions.

Metrics:
- retrieval_hit_rate: share of questions whose expected_doc appears in top-k.
- dont_know_correctness: share of "trap" questions correctly answered as "don't know"
  AND non-trap questions answered (not falsely "don't know").
- citation_accuracy_auto: heuristic — every [doc_id, section] citation in the answer
  must reference a doc_id present in the index and a section that exists in the
  retrieved context. Reported as fraction of answers with all citations valid.
- latency: p50 / p95 end-to-end.

Manual citation accuracy is documented separately in README (human sample).

Run (retrieval-only, no LLM cost):
    uv run python scripts/evaluate.py --retrieval-only

Run (full, needs LLM key):
    uv run python scripts/evaluate.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

_CITATION_RE = re.compile(r"\[([^\[\],]+?),\s*([^\]]+?)\]")


def load_golden(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _known_doc_ids() -> set[str]:
    from scripts.ingest import load_documents

    settings = get_settings()
    docs = load_documents(settings.docs_path)
    return {d["doc_id"] for d in docs}


def _sections_by_doc() -> dict[str, set[str]]:
    """Map doc_id -> set of section titles (from markdown) and chunk sections."""
    from scripts.ingest import load_documents

    settings = get_settings()
    sections: dict[str, set[str]] = {}
    for d in load_documents(settings.docs_path):
        sections.setdefault(d["doc_id"], set()).add(d["section"])
    # Also include chunk-level sections stored in the FAISS index.
    try:
        from app.rag import get_vectorstore

        store = get_vectorstore()
        for _, doc in getattr(store, "docstore", _Empty()).__dict__.get("_dict", {}).items():
            md = getattr(doc, "metadata", {})
            if md:
                sections.setdefault(md.get("doc_id", ""), set()).add(
                    md.get("section", "")
                )
    except Exception:  # noqa: BLE001 - index may be absent
        pass
    return sections


class _Empty:
    def __init__(self):
        self.__dict__["_dict"] = {}


def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def _median(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) // 2


def _citations_valid(
    cites: list[tuple[str, str]],
    known_docs: set[str],
    sections: dict[str, set[str]],
) -> bool:
    """Heuristic: every [doc_id, section] references a known doc and matches a section.

    Section match is lenient: a citation section is valid if it overlaps
    (substring either way) with any indexed section title of that document.
    This tolerates the merged "DocTitle — Section" titles produced by ingest.
    """
    if not cites:
        return True
    for doc_id, section in cites:
        doc_id = doc_id.strip()
        section = section.strip()
        if doc_id not in known_docs:
            return False
        candidate_sections = sections.get(doc_id, set())
        if not candidate_sections:
            continue
        if not any(section == cs or section in cs or cs in section for cs in candidate_sections):
            return False
    return True


def run(retrieval_only: bool) -> dict:
    settings = get_settings()
    golden_path = ROOT / "data" / "golden_questions.json"
    golden = load_golden(golden_path)

    from app.rag import _llm_says_dont_know, answer_question, retrieve

    known_docs = _known_doc_ids()
    sections = _sections_by_doc()

    hits = 0
    retrieval_denom = 0
    dk_correct = 0
    citation_valid_answers = 0
    total_answered = 0
    latencies: list[int] = []
    rows: list[dict] = []

    for item in golden:
        q = item["question"]
        expected_doc = item.get("expected_doc")
        should_dk = item.get("should_say_dont_know", False)
        use_tool = item.get("use_tool")

        scored = retrieve(q, top_k=settings.top_k)
        retrieved_ids = [d.metadata.get("doc_id") for d, _ in scored]

        if use_tool:
            # Retrieval hit is not meaningful for tool-composed answers.
            hit = None
        else:
            hit = expected_doc is None or expected_doc in retrieved_ids
            retrieval_denom += 1
            if hit:
                hits += 1

        row = {
            "id": item["id"],
            "question": q,
            "retrieval_hit": hit,
            "expected_doc": expected_doc,
            "retrieved": retrieved_ids[: settings.top_k],
        }

        if not retrieval_only:
            t0 = time.perf_counter()
            use_tool = item.get("use_tool")
            if use_tool == "generate_weekly_status":
                from app.agent import generate_weekly_status

                wk = generate_weekly_status()
                latency = int((time.perf_counter() - t0) * 1000)
                latencies.append(latency)
                total_answered += 1
                got_dk = "нет данных в документах" in wk.report_md.lower()
                dk_ok = got_dk == should_dk
                if dk_ok:
                    dk_correct += 1
                cites = _CITATION_RE.findall(wk.report_md)
                cites_valid = _citations_valid(cites, known_docs, sections)
                if wk.report_md and not got_dk and cites_valid:
                    citation_valid_answers += 1
                row.update(
                    {
                        "dont_know": got_dk,
                        "dont_know_ok": dk_ok,
                        "citations": cites,
                        "citations_valid": cites_valid,
                        "latency_ms": latency,
                        "tool": use_tool,
                    }
                )
                rows.append(row)
                continue

            resp = answer_question(q, top_k=settings.top_k)
            latencies.append(int((time.perf_counter() - t0) * 1000))
            total_answered += 1

            got_dk = resp.dont_know or _llm_says_dont_know(resp.answer)
            dk_ok = got_dk == should_dk
            if dk_ok:
                dk_correct += 1

            # Auto citation accuracy: all [doc_id, section] must be known & relevant.
            cites = _CITATION_RE.findall(resp.answer)
            cites_valid = _citations_valid(cites, known_docs, sections)
            if resp.answer and not got_dk and cites_valid:
                citation_valid_answers += 1

            row.update(
                {
                    "dont_know": got_dk,
                    "dont_know_ok": dk_ok,
                    "citations": cites,
                    "citations_valid": cites_valid,
                    "latency_ms": resp.latency_ms,
                }
            )

        rows.append(row)

    n = len(golden)
    result = {
        "n_questions": n,
        "retrieval_hit_rate": round(hits / retrieval_denom, 4) if retrieval_denom else 0.0,
        "retrieval_questions": retrieval_denom,
        "rows": rows,
    }
    if not retrieval_only:
        result.update(
            {
                "dont_know_correctness": round(dk_correct / n, 4) if n else 0.0,
                "citation_accuracy_auto": round(
                    citation_valid_answers / max(1, total_answered), 4
                ),
                "latency_p50_ms": _median(latencies),
                "latency_p95_ms": _p95(latencies),
            }
        )
    return result


def _print_report(result: dict, retrieval_only: bool) -> None:
    print("=" * 70)
    print("ОЦЕНКА КАЧЕСТВА — golden questions")
    print("=" * 70)
    for r in result["rows"]:
        if r["retrieval_hit"] is None:
            mark = "•"  # tool-composed, retrieval not applicable
        else:
            mark = "✓" if r["retrieval_hit"] else "✗"
        extra = ""
        if not retrieval_only:
            dk = "DK" if r.get("dont_know") else "ans"
            ok = "ok" if r.get("dont_know_ok") else "FAIL"
            extra = f" | {dk}/{ok} | cites={r.get('citations_valid')}"
        print(f"{mark} {r['id']}: {r['question'][:50]!r}{extra}")
        print(f"    retrieved={r['retrieved']}")

    print("-" * 70)
    print(
        f"Retrieval hit rate      : {result['retrieval_hit_rate']:.0%} "
        f"({result['retrieval_questions']} retrieval questions)"
    )
    if not retrieval_only:
        print(f"Don't-know correctness  : {result['dont_know_correctness']:.0%}")
        print(f"Citation accuracy (auto): {result['citation_accuracy_auto']:.0%}")
        print(f"Latency p50 / p95       : {result['latency_p50_ms']} / {result['latency_p95_ms']} мс")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG quality on golden questions")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip LLM calls; only compute retrieval hit rate (no API cost).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to write full JSON results.",
    )
    args = parser.parse_args()

    result = run(retrieval_only=args.retrieval_only)
    _print_report(result, args.retrieval_only)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Results written to {args.json_out}")


if __name__ == "__main__":
    main()
