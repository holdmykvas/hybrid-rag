import json
import os
import re
from collections import defaultdict
from llama_index.core.retrievers import QueryFusionRetriever

import rag_setup
from llama_index.core import VectorStoreIndex
MODE="hybrid"

def normalize(text):
    normalized = re.sub(r"\s+", " ", text)

    return normalized.lower()

with open("eval/test.json", "r",encoding="utf-8") as f:
    data = json.load(f)

retrievers = {}

rag_setup.configure_models()
index = VectorStoreIndex.from_vector_store(rag_setup.get_hybrid_vector_store())
dense = index.as_retriever(similarity_top_k = 10,vector_store_query_mode="default")
keyword = index.as_retriever(similarity_top_k = 10, vector_store_query_mode="sparse")
fusion = QueryFusionRetriever([dense,keyword], similarity_top_k = 3, num_queries = 1, mode="reciprocal_rerank", use_async=False )

retrievers = {"dense": dense,
        "keyword": keyword,
        "hybrid": fusion}

retriever = retrievers[MODE]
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
with open(f"eval/results/{MODE}.json", "w",encoding="utf-8") as f:
    json.dump(records, f, indent=2)