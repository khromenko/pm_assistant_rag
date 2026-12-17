"""Tests for eval metrics, judge parsing and the regression gate (ТЗ §2.2)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.eval_metrics import (
    SectionIndex,
    check_citations,
    compare_with_baseline,
    split_citations,
    split_sentences,
    stems,
    terms,
)
from app.judge import JudgeError, judge_answer, parse_verdict


# --- corpus index & citations -------------------------------------------------

def _index() -> SectionIndex:
    return SectionIndex.from_documents(
        [
            {
                "doc_id": "03_risks.md",
                "section": "Реестр открытых рисков",
                "text": "R-01 задержка интеграции с вендором NRT Storage владелец Дмитрий Прохоров",
            },
            {
                "doc_id": "08_status_2026-11-21.md",
                "section": "2. Открытые риски и владельцы",
                "text": "Пилот NRT Storage запущен 2026-11-17, риск R-01 снижен по влиянию",
            },
        ]
    )


def test_terms_drop_stopwords_and_short_words():
    # "документах" and "ов" are generic; "R-01" stays: ids carry meaning.
    assert terms("В документах нет данных о риске R-01") == {"данных", "риске", "r-01"}
    assert "о" not in terms("о проекте")


def test_split_citations_and_lenient_section_lookup():
    assert split_citations("Ответ [03_risks.md, Реестр открытых рисков].") == [
        ("03_risks.md", "Реестр открытых рисков")
    ]
    index = _index()
    assert index.section_text("03_risks.md", "Реестр открытых рисков")
    # shorter citation of a longer title must resolve too
    assert index.section_text("08_status_2026-11-21.md", "Открытые риски и владельцы")
    assert index.section_text("03_risks.md", "Несуществующий раздел") is None


def test_check_citations_supported_and_invalid():
    index = _index()
    answer = (
        "Риск R-01 связан с задержкой интеграции с вендором, владелец Дмитрий Прохоров "
        "[03_risks.md, Реестр открытых рисков].\n"
        "Пилот запущен 2026-11-17 [08_status_2026-11-21.md, Открытые риски и владельцы]."
    )
    check = check_citations(answer, index)
    assert check.total == 2
    assert check.existing == 2
    assert check.all_valid
    assert check.all_supported

    invalid = check_citations("Факт [99_unknown.md, Раздел].", index)
    assert invalid.existing == 0 and not invalid.all_valid


def test_check_citations_flags_unsupported_claim():
    index = _index()
    answer = "Бюджет проекта составил 300 миллионов рублей на маркетинг [03_risks.md, Реестр открытых рисков]."
    check = check_citations(answer, index)
    assert check.all_valid  # section exists
    assert not check.all_supported
    assert check.unsupported


def test_answer_without_citations_is_not_valid():
    check = check_citations("Просто ответ без ссылок.", _index())
    assert check.total == 0
    assert not check.all_valid
    assert not check.all_supported


def test_stems_absorb_russian_inflections():
    assert stems("дедупликации") == stems("дедупликация")
    assert stems("добавлена") & stems("добавить")
    assert "пилот" in stems("пилота")


def test_citation_support_ignores_words_from_the_citation_itself():
    """Doc ids and section titles inside [..] must not count as claim terms."""
    index = SectionIndex.from_documents(
        [
            {
                "doc_id": "02_roadmap.md",
                "section": "Изменения за последние две недели",
                "text": "Начало пилота сдвинуто с 2026-11-10 на 2026-11-17",
            }
        ]
    )
    answer = "Начало пилота сдвинуто на 2026-11-17 [02_roadmap.md, Изменения за последние две недели]."

    check = check_citations(answer, index)

    assert check.all_valid
    assert check.all_supported, check.unsupported


def test_split_sentences_does_not_break_numbered_section_titles():
    """`[07_status.md, 4. Принятые решения]` must survive sentence splitting."""
    text = (
        "Решения: S1 сдвиг пилота [07_status_2026-11-14.md, 4. Принятые решения]. "
        "Второе предложение без ссылки."
    )
    pieces = split_sentences(text)

    assert len(pieces) == 2
    assert "[07_status_2026-11-14.md, 4. Принятые решения]" in pieces[0]
    assert split_citations(pieces[0]) == [("07_status_2026-11-14.md", "4. Принятые решения")]


def test_numbered_section_citation_is_counted():
    index = SectionIndex.from_documents(
        [
            {
                "doc_id": "07_status_2026-11-14.md",
                "section": "4. Принятые решения",
                "text": "Решение S1: сдвинуть начало пилота NRT Storage на 2026-11-17",
            }
        ]
    )
    answer = "Решение S1: сдвиг пилота на 2026-11-17 [07_status_2026-11-14.md, 4. Принятые решения]."

    check = check_citations(answer, index)

    assert check.total == 1
    assert check.all_valid and check.all_supported


# --- aggregate ---------------------------------------------------------------

def test_aggregate_metrics_and_categories():
    from scripts.evaluate import aggregate

    rows = [
        {
            "id": "a", "category": "fact", "retrieval_hit": True, "dont_know": False,
            "dont_know_ok": True, "citations_total": 1, "citations_existing": 1,
            "citations_supported": True, "judge": {"groundedness": 5, "relevance": True},
        },
        {
            "id": "b", "category": "fact", "retrieval_hit": False, "dont_know": False,
            "dont_know_ok": True, "citations_total": 1, "citations_existing": 1,
            "citations_supported": False, "judge": {"groundedness": 4, "relevance": False},
        },
        {
            "id": "c", "category": "trap", "retrieval_hit": True, "dont_know": True,
            "dont_know_ok": True, "citations_total": 0, "citations_existing": 0,
            "citations_supported": False, "judge": None,
        },
    ]

    result = aggregate(rows, [100, 200, 300])

    assert result["n_questions"] == 3
    assert result["retrieval_hit_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["dont_know_correctness"] == 1.0
    assert result["citation_validity"] == 1.0
    assert result["citation_accuracy_auto"] == 0.5
    assert result["groundedness"] == 1.0  # both scores >= 4
    assert result["answer_relevance"] == 0.5
    assert result["latency_p50_ms"] == 200
    assert result["latency_p95_ms"] == 300
    assert result["categories"]["trap"]["dont_know_correctness"] == 1.0
    assert result["categories"]["fact"]["retrieval_hit_rate"] == 0.5


# --- judge parsing -----------------------------------------------------------

def test_parse_verdict_accepts_plain_and_fenced_json():
    plain = '{"groundedness": 5, "relevance": "yes", "reason": "всё подтверждено"}'
    fenced = '```json\n{"groundedness": 3, "relevance": "no", "reason": "часть без опоры"}\n```'
    with_prose = 'Вот оценка:\n{"groundedness": 4, "relevance": true, "reason": "ok"}\nГотово.'

    assert parse_verdict(plain).groundedness == 5
    assert parse_verdict(fenced).relevance is False
    assert parse_verdict(with_prose).groundedness == 4


@pytest.mark.parametrize(
    "bad",
    [
        "не json",
        '{"groundedness": 7, "relevance": "yes"}',
        '{"groundedness": 5, "relevance": "maybe"}',
        '{"relevance": "yes"}',
    ],
)
def test_parse_verdict_rejects_bad_payloads(bad):
    with pytest.raises(JudgeError):
        parse_verdict(bad)


def test_judge_retries_once_then_succeeds():
    replies = iter(["мусор", '{"groundedness": 4, "relevance": "yes", "reason": "ok"}'])
    llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content=next(replies)))

    verdict = judge_answer("вопрос", "контекст", "ответ", llm=llm)
    assert verdict.groundedness == 4
    assert verdict.relevance is True


def test_judge_gives_up_after_second_bad_reply():
    llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="мусор"))

    with pytest.raises(JudgeError):
        judge_answer("вопрос", "контекст", "ответ", llm=llm)


def test_judge_provider_failure_is_judge_error():
    def boom(messages):
        raise TimeoutError("provider timeout")

    with pytest.raises(JudgeError):
        judge_answer("вопрос", "контекст", "ответ", llm=SimpleNamespace(invoke=boom))


# --- regression gate ---------------------------------------------------------

def _metrics(**overrides) -> dict:
    base = {
        "retrieval_hit_rate": 0.97,
        "citation_validity": 1.0,
        "citation_accuracy_auto": 0.90,
        "groundedness": 0.90,
        "dont_know_correctness": 1.0,
        "answer_relevance": 0.90,
        "latency_p95_ms": 3000,
    }
    base.update(overrides)
    return base


def test_gate_passes_on_equal_metrics():
    assert compare_with_baseline(_metrics(), _metrics()) == []


def test_gate_fails_on_drop_more_than_two_points():
    problems = compare_with_baseline(_metrics(groundedness=0.87), _metrics())
    assert [p.metric for p in problems] == ["groundedness"]
    assert "п.п." in problems[0].describe()


def test_gate_tolerates_drop_within_two_points():
    assert compare_with_baseline(_metrics(groundedness=0.88), _metrics()) == []


def test_gate_fails_when_metric_is_missing_on_either_side():
    current = _metrics()
    current.pop("answer_relevance")
    problems = compare_with_baseline(current, _metrics())
    assert [p.metric for p in problems] == ["answer_relevance"]

    baseline = _metrics()
    baseline.pop("citation_validity")
    problems = compare_with_baseline(_metrics(), baseline)
    assert [p.metric for p in problems] == ["citation_validity"]


def test_citation_accuracy_is_not_gated_by_default():
    """Термовый оверлап шумит ±16 п.п.; в гейте он только по --strict-citation."""
    assert compare_with_baseline(_metrics(citation_accuracy_auto=0.5), _metrics()) == []

    problems = compare_with_baseline(
        _metrics(citation_accuracy_auto=0.5), _metrics(), strict_citation=True
    )
    assert [p.metric for p in problems] == ["citation_accuracy_auto"]


def test_latency_is_not_gated_by_default():
    """30-question evals: p95 noise exceeds 25%, latency is informational."""
    assert compare_with_baseline(_metrics(latency_p95_ms=9000), _metrics()) == []


def test_gate_fails_on_latency_growth_when_enabled():
    problems = compare_with_baseline(
        _metrics(latency_p95_ms=4000), _metrics(), check_latency=True
    )
    assert [p.metric for p in problems] == ["latency_p95_ms"]

    assert compare_with_baseline(
        _metrics(latency_p95_ms=3700), _metrics(), check_latency=True
    ) == []


def test_recompute_refuses_legacy_runs_without_answers(tmp_path):
    """Старые прогоны (до P5) не хранят ответы — пересчёт метрик по ним невозможен."""
    import json

    from scripts.evaluate import recompute_citation_metrics

    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "n_questions": 1,
                "rows": [
                    {
                        "id": "q01",
                        "question": "Q",
                        "retrieval_hit": True,
                        "dont_know": False,
                        "dont_know_ok": True,
                        "citations": [["03_risks.md", "Реестр открытых рисков"]],
                        "citations_valid": True,
                        "latency_ms": 100,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="без текстов ответов"):
        recompute_citation_metrics(legacy)
