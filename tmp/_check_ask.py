from app.rag import answer_question

qs = [
    "Какие открытые риски по проекту и кто их владельцы?",
    "Запущен ли сейчас пилот NRT Storage?",
    "Какой бюджет у проекта на 2027 год?",
]
for q in qs:
    r = answer_question(q)
    print("=" * 70)
    print("Q:", q)
    print(f"dont_know={r.dont_know}  latency_ms={r.latency_ms}")
    print("A:", r.answer)
    print("Sources:", [(s.doc_id, s.section, s.score) for s in r.sources[:3]])
