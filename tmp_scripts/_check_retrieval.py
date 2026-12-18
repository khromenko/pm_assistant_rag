from app.rag import retrieve, is_index_ready

print("index ready:", is_index_ready())
qs = [
    "Какие открытые риски по проекту и кто их владельцы?",
    "Запущен ли сейчас пилот NRT Storage?",
    "Какой бюджет у проекта на 2027 год?",
    "Какие зависимости между потоками сейчас критичны?",
    "Сколько команд участвует в проекте?",
]
for q in qs:
    res = retrieve(q, top_k=3)
    print("\nQ:", q)
    for doc, score in res:
        md = doc.metadata
        print(f"  {score:.3f}  {md['doc_id']} / {md['section']}")
