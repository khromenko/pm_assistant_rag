"""Structural validation of the 30-question golden set (ТЗ §2.2, DoD п.3)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from scripts.ingest import load_documents

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "data" / "golden_questions.json"
DOCS_PATH = ROOT / "data" / "docs"

# Exact breakdown from the task spec (§2.2).
EXPECTED_CATEGORIES = {
    "fact": 6,
    "multi_doc": 6,
    "versions": 5,
    "trap": 6,
    "out_of_domain": 4,
    "numbers_owners": 3,
}


@pytest.fixture(scope="module")
def golden() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sections() -> dict[str, set[str]]:
    by_doc: dict[str, set[str]] = {}
    for item in load_documents(DOCS_PATH):
        by_doc.setdefault(item["doc_id"], set()).add(item["section"])
    return by_doc


def test_exactly_30_questions_with_unique_ids(golden):
    assert len(golden) == 30
    ids = [item["id"] for item in golden]
    assert len(ids) == len(set(ids))


def test_category_breakdown_matches_spec(golden):
    counts = Counter(item["category"] for item in golden)
    assert dict(counts) == EXPECTED_CATEGORIES


def test_every_question_has_required_fields(golden):
    for item in golden:
        assert item["question"].strip(), item["id"]
        assert "category" in item, item["id"]
        assert "should_say_dont_know" in item, item["id"]


def test_traps_and_out_of_domain_expect_dont_know(golden):
    for item in golden:
        if item["category"] in {"trap", "out_of_domain"}:
            assert item["should_say_dont_know"] is True, item["id"]
            assert item["expected_doc"] is None, item["id"]
            assert item["expected_answer_points"] == [], item["id"]


def test_answerable_questions_have_doc_section_and_points(golden):
    for item in golden:
        if item["category"] in {"trap", "out_of_domain"}:
            continue
        assert item["should_say_dont_know"] is False, item["id"]
        assert item["expected_doc"], item["id"]
        assert item["expected_section"], item["id"]
        assert item["expected_answer_points"], item["id"]


def test_expected_docs_and_sections_exist_in_corpus(golden, sections):
    """An expectation pointing at a non-existent doc/section is a broken test."""
    problems: list[str] = []
    for item in golden:
        doc_id = item["expected_doc"]
        if doc_id is None:
            continue
        if doc_id not in sections:
            problems.append(f"{item['id']}: unknown doc_id {doc_id}")
            continue
        expected = item["expected_section"]
        candidates = sections[doc_id]
        if not any(
            expected == section or expected in section or section in expected
            for section in candidates
        ):
            problems.append(
                f"{item['id']}: section {expected!r} not in {doc_id} "
                f"(have: {sorted(candidates)[:4]}…)"
            )
    assert not problems, "\n".join(problems)


def test_weekly_status_question_keeps_its_tool(golden):
    tooled = [item for item in golden if item.get("use_tool")]
    assert [item["id"] for item in tooled] == ["q07"]
    assert tooled[0]["use_tool"] == "generate_weekly_status"
