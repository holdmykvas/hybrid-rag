import json
import os
import re
from collections import defaultdict

import rag_setup
from llama_index.core import VectorStoreIndex

def normalize(text):
    normalized = re.sub(r"\s+", " ", text)

    return normalized.lower()

with open("eval/test.json", "r",encoding="utf-8") as f:
    data = json.load(f)

rag_setup.configure_models()
index = VectorStoreIndex.from_vector_store(rag_setup.get_vector_store())
retriever = index.as_retriever(similarity_top_k = 3)

records = []
for entry in data:
    if entry["evidence"] == "":
        continue
    evidence = normalize(entry["evidence"])
    rank = None
    results = retriever.retrieve(entry["question"])

    for pos, result in enumerate(results,start=1):
        chunk_text = normalize(result.text)

        if evidence in chunk_text:
            rank = pos
            break

    records.append(
        {
            "id": entry["id"],
            "category": entry["category"],
            "rank": rank,
            "hit": bool(rank)
        })



summary = defaultdict(list)
for entry in records:
    summary[entry["category"]].append(entry["hit"])

for category,hits in summary.items():
    total = len(hits)
    hit_count = sum(hits)
    print(f"{category:12} {hit_count}/{total}  {hit_count / total:.2f}")

all_hits = [entry["hit"] for entry in records]


total = len(all_hits)
hit_count = sum(all_hits)
print(f"{'OVERALL':12} {hit_count}/{total}  {hit_count / total:.2f}")

os.makedirs("eval/results", exist_ok=True)
with open("eval/results/dense_baseline.json", "w",encoding="utf-8") as f:
    json.dump(records, f, indent=2)