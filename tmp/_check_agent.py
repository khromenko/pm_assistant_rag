from app.agent import get_open_risks, get_dependencies, generate_weekly_status, route

print("=== TOOL: get_open_risks ===")
r = get_open_risks()
print(r.text[:600])

print("\n=== TOOL: get_dependencies ===")
d = get_dependencies()
print(d.text[:600])

print("\n=== ROUTER ===")
for q in ["Какие риски?", "Какие зависимости критичны?", "Сгенерируй недельный статус"]:
    res = route(q)
    print(f"Q: {q!r} -> tool={res.tool}")

print("\n=== WEEKLY STATUS (LLM) ===")
resp = generate_weekly_status()
print(f"latency_ms={resp.latency_ms}, sources={len({s.doc_id for s in resp.sources})} docs")
print(resp.report_md[:1500])
