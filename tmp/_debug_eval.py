import json

from app.rag import answer_question

data = json.load(open("data/golden_questions.json", encoding="utf-8"))
for item in data:
    if item["id"] in {"q03", "q07"}:
        r = answer_question(item["question"])
        print("=" * 70)
        print(item["id"], ":", item["question"])
        print(f"dont_know={r.dont_know}")
        print("ANSWER:", r.answer[:900])
        print("SOURCES:", [(s.doc_id, s.section, s.score) for s in r.sources[:4]])
