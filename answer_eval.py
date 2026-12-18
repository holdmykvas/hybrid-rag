import json
import os
import time

import query_rewrite
import rag_setup

rag_setup.configure_models()
query_engine = rag_setup.build_query_engine("documents_hybrid_256")

with open("eval/test.json", "r", encoding="utf-8") as f:
    data = json.load(f)

records = []
for entry in data:
    question = query_rewrite.rewrite_query(entry["question"])

    start_time = time.perf_counter()
    response = query_engine.query(question)
    answer = str(response)
    end_time = time.perf_counter()

    refused = "i don't know" in answer.lower()
    seconds = round(end_time - start_time, 1)

    sourcelist = []
    for node in response.source_nodes:
        source = node.text
        sourcelist.append(source)

    records.append({
        "id": entry["id"],
        "category": entry["category"],
        "question": entry["question"],
        "reference": entry["reference"],
        "sources": sourcelist,
        "answer": answer,
        "refused": refused,
        "seconds": seconds,
    })
    print(f"{entry['id']} refused={refused} {seconds}s")

# summary
unanswerable = [r["refused"] for r in records if r["category"] == "unanswerable"]
answerable = [r["refused"] for r in records if r["category"] != "unanswerable"]
all_seconds = [r["seconds"] for r in records]

print()
print(f"Correct refusals (unanswerable): {sum(unanswerable)}/{len(unanswerable)}")
print(f"False refusals (answerable):     {sum(answerable)}/{len(answerable)}")
print(f"Average time per question:       {sum(all_seconds) / len(all_seconds):.1f}s")

# save
os.makedirs("eval/results", exist_ok=True)
with open("eval/results/answers_baseline_sources_v2.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2, ensure_ascii=False)