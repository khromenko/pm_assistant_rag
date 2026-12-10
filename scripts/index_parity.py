"""Parity check between index backends (ТЗ §2.9).

Runs the same golden questions through FAISS and ClickHouse, compares:
- retrieval hit@k per backend (doc-level),
- top-1 agreement (same doc_id on top),
- score drift on the top hit.

Requires both backends to be built:
    python scripts/ingest.py                                  # faiss
    INDEX_BACKEND=clickhouse python scripts/ingest.py         # clickhouse
    python scripts/index_parity.py --json-out data/index_parity.json

Usage:
    python scripts/index_parity.py [--top-k 4] [--json-out path]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.index.faiss_backend import FaissIndex

GOLDEN_PATH = ROOT / "data" / "golden_questions.json"


def _top_ids(results: list, k: int) -> list[str]:
    return [str(doc.metadata.get("doc_id", "")) for doc, _ in results[:k]]


def run(top_k: int = 4) -> dict:
    from app.index.clickhouse_backend import ClickHouseIndex

    settings = get_settings()
    faiss_index = FaissIndex(settings.index_path)
    clickhouse_index = ClickHouseIndex(
        url=settings.clickhouse_url,
        database=settings.clickhouse_database,
        table=settings.clickhouse_table,
    )

    if not faiss_index.is_ready():
        raise SystemExit(f"FAISS index is not ready at {settings.index_path}")
    if not clickhouse_index.is_ready():
        raise SystemExit(f"ClickHouse index is not ready at {settings.clickhouse_url}")

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rows: list[dict] = []
    hits = {"faiss": 0, "clickhouse": 0}
    retrieval_n = 0
    top1_same = 0
    score_diffs: list[float] = []

    for item in golden:
        if item.get("use_tool"):
            continue
        question = item["question"]
        expected = item.get("expected_doc")
        faiss_results = faiss_index.search(question, k=top_k)
        ch_results = clickhouse_index.search(question, k=top_k)
        ids_faiss = _top_ids(faiss_results, top_k)
        ids_ch = _top_ids(ch_results, top_k)

        retrieval_n += 1
        hit_faiss = expected is None or expected in ids_faiss
        hit_ch = expected is None or expected in ids_ch
        hits["faiss"] += int(hit_faiss)
        hits["clickhouse"] += int(hit_ch)

        same_top1 = bool(ids_faiss) and bool(ids_ch) and ids_faiss[0] == ids_ch[0]
        top1_same += int(same_top1)
        if faiss_results and ch_results:
            score_diffs.append(abs(float(faiss_results[0][1]) - float(ch_results[0][1])))

        rows.append(
            {
                "id": item["id"],
                "expected_doc": expected,
                "faiss_top": ids_faiss,
                "clickhouse_top": ids_ch,
                "hit_faiss": hit_faiss,
                "hit_clickhouse": hit_ch,
                "top1_same": same_top1,
            }
        )

    return {
        "questions": retrieval_n,
        "top_k": top_k,
        "faiss_hit_rate": round(hits["faiss"] / retrieval_n, 4) if retrieval_n else 0.0,
        "clickhouse_hit_rate": round(hits["clickhouse"] / retrieval_n, 4) if retrieval_n else 0.0,
        "top1_agreement": round(top1_same / retrieval_n, 4) if retrieval_n else 0.0,
        "max_top1_score_diff": round(max(score_diffs), 4) if score_diffs else 0.0,
        "mean_top1_score_diff": round(sum(score_diffs) / len(score_diffs), 4) if score_diffs else 0.0,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FAISS vs ClickHouse retrieval parity")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    result = run(top_k=args.top_k)
    print("=" * 76)
    print("СРАВНЕНИЕ БЭКЕНДОВ ИНДЕКСА — FAISS vs ClickHouse")
    print("=" * 76)
    print(f"вопросов: {result['questions']}, top_k = {result['top_k']}")
    print(f"  hit@{result['top_k']} FAISS       : {result['faiss_hit_rate']:.1%}")
    print(f"  hit@{result['top_k']} ClickHouse  : {result['clickhouse_hit_rate']:.1%}")
    print(f"  совпадение top-1          : {result['top1_agreement']:.1%}")
    print(f"  расхождение top1 score    : mean {result['mean_top1_score_diff']:.4f}, "
          f"max {result['max_top1_score_diff']:.4f}")
    mismatched = [row for row in result["rows"] if row["faiss_top"][:1] != row["clickhouse_top"][:1]]
    if mismatched:
        print()
        print("  Вопросы с разным top-1:")
        for row in mismatched:
            print(f"   - {row['id']}: faiss={row['faiss_top'][:1]} ch={row['clickhouse_top'][:1]}")
    print("=" * 76)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Отчёт записан в {args.json_out}")


if __name__ == "__main__":
    main()
