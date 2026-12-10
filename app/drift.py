"""Drift analysis over traces (ТЗ §2.3, DoD п.6).

Three drifts are kept apart, as the spec demands:
- data drift     — corpus changed: hit rate down, low retrieval scores up;
- question drift — users ask something else: out-of-domain share up, top1 down;
- model drift    — same questions, different answers: per-question regression.

Everything is computed from real trace files; there is no synthetic "previous
week". If only one window exists, the report says so and shows that window.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

LOW_SCORE_MARGIN = 0.05  # «низкий score» = top1 ниже min_score на этот запас


def load_trace_rows(path: str | Path) -> tuple[list[dict], int]:
    """Return (rows, broken_lines)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Traces not found: {path}")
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


def _parse_ts(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def filter_window(rows: list[dict], since: str = "", until: str = "") -> list[dict]:
    since_dt = _parse_ts(since) if since else None
    until_dt = _parse_ts(until) if until else None
    if not since_dt and not until_dt:
        return list(rows)
    selected = []
    for row in rows:
        ts = _parse_ts(str(row.get("ts", "")))
        if ts is None:
            continue
        if since_dt and ts < since_dt:
            continue
        if until_dt and ts > until_dt:
            continue
        selected.append(row)
    return selected


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def top1_score(row: dict) -> float | None:
    retrieval = row.get("retrieval") or []
    if not retrieval:
        return None
    try:
        return float(retrieval[0].get("score"))
    except (TypeError, ValueError):
        return None


def summarize_window(
    rows: list[dict],
    min_score: float = 0.30,
    category_by_question: dict[str, str] | None = None,
) -> dict:
    """Aggregate one window of traces into drift indicators."""
    category_by_question = category_by_question or {}
    scores: list[float] = []
    dk = 0
    errors = 0
    low = 0
    by_category: dict[str, dict] = defaultdict(lambda: {"n": 0, "dk": 0, "scores": []})
    by_route: dict[str, int] = defaultdict(int)

    for row in rows:
        score = top1_score(row)
        category = category_by_question.get(str(row.get("question", "")), "unknown")
        bucket = by_category[category]
        bucket["n"] += 1
        by_route[str(row.get("route", "?"))] += 1
        if row.get("don_t_know"):
            dk += 1
            bucket["dk"] += 1
        if row.get("status") == "error":
            errors += 1
        if score is not None:
            scores.append(score)
            bucket["scores"].append(score)
            if score < min_score:
                low += 1

    categories = {}
    for name, bucket in sorted(by_category.items()):
        categories[name] = {
            "n": bucket["n"],
            "don_t_know_share": round(bucket["dk"] / bucket["n"], 4) if bucket["n"] else 0.0,
            "top1_p50": round(percentile(bucket["scores"], 0.5), 4) if bucket["scores"] else None,
            "low_score_share": (
                round(sum(1 for s in bucket["scores"] if s < min_score) / len(bucket["scores"]), 4)
                if bucket["scores"]
                else None
            ),
        }

    return {
        "requests": len(rows),
        "with_retrieval": len(scores),
        "top1_p10": round(percentile(scores, 0.10), 4) if scores else None,
        "top1_p50": round(percentile(scores, 0.50), 4) if scores else None,
        "top1_p90": round(percentile(scores, 0.90), 4) if scores else None,
        "don_t_know_share": round(dk / len(rows), 4) if rows else 0.0,
        "low_score_share": round(low / len(scores), 4) if scores else None,
        "error_share": round(errors / len(rows), 4) if rows else 0.0,
        "routes": dict(sorted(by_route.items())),
        "categories": categories,
    }


@dataclass
class QuestionDelta:
    question: str
    category: str
    prev_n: int
    cur_n: int
    prev_top1: float | None
    cur_top1: float | None
    prev_dk: float
    cur_dk: float

    @property
    def score_drop(self) -> float:
        if self.prev_top1 is None or self.cur_top1 is None:
            return 0.0
        return round(self.prev_top1 - self.cur_top1, 4)


@dataclass
class DriftDiff:
    improvements: list[QuestionDelta] = field(default_factory=list)
    regressions: list[QuestionDelta] = field(default_factory=list)
    only_previous: int = 0
    only_current: int = 0


def per_question(rows: list[dict]) -> dict[str, dict]:
    stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "scores": [], "dk": 0})
    for row in rows:
        key = str(row.get("question", ""))
        stats[key]["n"] += 1
        score = top1_score(row)
        if score is not None:
            stats[key]["scores"].append(score)
        stats[key]["dk"] += int(bool(row.get("don_t_know")))
    return stats


def compare_windows(
    previous: list[dict],
    current: list[dict],
    category_by_question: dict[str, str] | None = None,
    top_n: int = 5,
) -> DriftDiff:
    """Per-question «было → стало» over questions present in both windows."""
    category_by_question = category_by_question or {}
    prev_stats = per_question(previous)
    cur_stats = per_question(current)

    diff = DriftDiff(
        only_previous=len(set(prev_stats) - set(cur_stats)),
        only_current=len(set(cur_stats) - set(prev_stats)),
    )
    deltas: list[QuestionDelta] = []
    for question in sorted(set(prev_stats) & set(cur_stats)):
        prev = prev_stats[question]
        cur = cur_stats[question]
        deltas.append(
            QuestionDelta(
                question=question[:90],
                category=category_by_question.get(question, "unknown"),
                prev_n=prev["n"],
                cur_n=cur["n"],
                prev_top1=round(sum(prev["scores"]) / len(prev["scores"]), 4) if prev["scores"] else None,
                cur_top1=round(sum(cur["scores"]) / len(cur["scores"]), 4) if cur["scores"] else None,
                prev_dk=round(prev["dk"] / prev["n"], 4) if prev["n"] else 0.0,
                cur_dk=round(cur["dk"] / cur["n"], 4) if cur["n"] else 0.0,
            )
        )

    # Regressions: score drop, or a question that started refusing.
    regressions = sorted(
        (d for d in deltas if d.score_drop > 0 or d.cur_dk > d.prev_dk),
        key=lambda d: (d.score_drop, d.cur_dk - d.prev_dk),
        reverse=True,
    )[:top_n]
    improvements = sorted(
        (d for d in deltas if d.score_drop < 0 or d.cur_dk < d.prev_dk),
        key=lambda d: (d.score_drop, d.cur_dk - d.prev_dk),
    )[:top_n]

    diff.regressions = regressions
    diff.improvements = improvements
    return diff


def load_golden_categories(path: str | Path) -> dict[str, str]:
    """question text -> category, for the golden set (traces may contain other questions)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {item["question"]: item.get("category", "unknown") for item in data}
