"""Tests for drift analysis over traces (ТЗ §2.3, DoD п.6)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.drift import (
    compare_windows,
    filter_window,
    load_golden_categories,
    load_trace_rows,
    percentile,
    summarize_window,
    top1_score,
)

ROOT = Path(__file__).resolve().parents[1]


def _row(question="Какой SLA?", score=0.8, ts="2026-12-09T10:00:00Z", dk=False, route="search_docs", status="ok"):
    return {
        "request_id": "r",
        "ts": ts,
        "question": question,
        "route": route,
        "status": status,
        "don_t_know": dk,
        "retrieval": [{"doc_id": "09_vendor_poc.md", "section": "SLA", "score": score}],
        "latency_ms": {"retrieval": 10, "llm": 100, "total": 110},
    }


def test_load_trace_rows_counts_broken_lines(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text(
        json.dumps(_row(), ensure_ascii=False) + "\nnot-json\n\n", encoding="utf-8"
    )
    rows, broken = load_trace_rows(path)
    assert len(rows) == 1 and broken == 1

    with pytest.raises(FileNotFoundError):
        load_trace_rows(tmp_path / "absent.jsonl")


def test_filter_window_respects_bounds():
    rows = [
        _row(ts="2026-12-01T00:00:00Z"),
        _row(ts="2026-12-05T12:00:00Z"),
        _row(ts="2026-12-10T00:00:00Z"),
    ]
    assert len(filter_window(rows)) == 3
    assert len(filter_window(rows, since="2026-12-05T00:00:00Z")) == 2
    assert len(filter_window(rows, until="2026-12-05T00:00:00Z")) == 1
    assert len(filter_window(rows, since="2026-12-02T00:00:00Z", until="2026-12-09T00:00:00Z")) == 1


def test_percentile_and_top1_score():
    assert percentile([0.1, 0.2, 0.3, 0.4, 0.5], 0.5) == 0.3
    assert percentile([], 0.5) == 0.0
    assert percentile([0.9], 0.9) == 0.9

    assert top1_score(_row(score=0.77)) == 0.77
    assert top1_score({"retrieval": []}) is None
    assert top1_score({"retrieval": [{"score": None}]}) is None


def test_summarize_window_metrics_and_categories():
    rows = [
        _row(score=0.9),
        _row(score=0.5),
        _row(score=0.1),  # ниже min_score 0.30
        _row(question="Сколько стоит доллар?", score=0.2, dk=True),
        _row(score=0.7, status="error", route="search_docs"),
    ]
    categories = {
        "Какой SLA?": "fact",
        "Сколько стоит доллар?": "out_of_domain",
    }

    summary = summarize_window(rows, min_score=0.30, category_by_question=categories)

    assert summary["requests"] == 5
    assert summary["with_retrieval"] == 5
    assert summary["top1_p50"] == pytest.approx(0.5)
    assert summary["don_t_know_share"] == pytest.approx(0.2)
    assert summary["low_score_share"] == pytest.approx(0.4)  # 0.1 и 0.2
    assert summary["error_share"] == pytest.approx(0.2)
    assert summary["categories"]["fact"]["n"] == 4
    assert summary["categories"]["out_of_domain"]["don_t_know_share"] == 1.0
    assert summary["routes"] == {"search_docs": 5}


def test_compare_windows_detects_score_drop_and_new_refusals():
    previous = [
        _row(question="Вопрос A", score=0.9),
        _row(question="Вопрос B", score=0.8),
        _row(question="Старый вопрос", score=0.5),
    ]
    current = [
        _row(question="Вопрос A", score=0.4),          # просадка score
        _row(question="Вопрос B", score=0.8, dk=True),  # стал отказывать
        _row(question="Новый вопрос", score=0.7),
    ]

    diff = compare_windows(previous, current, {"Вопрос A": "fact"}, top_n=5)

    assert diff.only_previous == 1
    assert diff.only_current == 1
    assert len(diff.regressions) == 2
    worst = diff.regressions[0]
    assert worst.question == "Вопрос A"
    assert worst.score_drop == pytest.approx(0.5)
    assert worst.category == "fact"
    assert diff.improvements == []


def test_compare_windows_is_stable_when_nothing_changed():
    rows = [_row(question="Q", score=0.8), _row(question="Q", score=0.7)]
    diff = compare_windows(rows, rows)
    assert diff.regressions == []
    assert diff.improvements == []
    assert diff.only_previous == diff.only_current == 0


def test_compare_windows_top_n_limits_rows():
    previous = [_row(question=f"Q{i}", score=0.9) for i in range(10)]
    current = [_row(question=f"Q{i}", score=0.2) for i in range(10)]
    diff = compare_windows(previous, current, top_n=3)
    assert len(diff.regressions) == 3


def test_golden_categories_cover_the_golden_set():
    categories = load_golden_categories(ROOT / "data" / "golden_questions.json")
    assert len(categories) == 30
    assert categories["Какой бюджет у проекта на 2027 год в рублях?"] == "trap"
