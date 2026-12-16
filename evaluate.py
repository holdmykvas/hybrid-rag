import json
import os
import re
from collections import defaultdict
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank

import query_rewrite
import rag_setup
from llama_index.core import VectorStoreIndex
MODE=("hybrid_pool10")
RERANK=True
REWRITE=True
TOP_K=3
CANDIDATES=10
TABLE = "documents_hybrid_256"


def normalize(text):
    normalized = re.sub(r"\s+", " ", text)

    return normalized.lower()

with open("eval/test.json", "r",encoding="utf-8") as f:
    data = json.load(f)

rag_setup.configure_models()
index = VectorStoreIndex.from_vector_store(rag_setup.get_hybrid_vector_store(table_name=TABLE))
dense = index.as_retriever(similarity_top_k =TOP_K,vector_store_query_mode="default")
keyword = index.as_retriever(similarity_top_k = TOP_K, vector_store_query_mode="sparse")
hybrid = QueryFusionRetriever([dense,keyword], similarity_top_k = TOP_K, num_queries = 1, mode="reciprocal_rerank", use_async=False )

dense_pool = index.as_retriever(similarity_top_k = CANDIDATES,vector_store_query_mode="default")
keyword_pool = index.as_retriever(similarity_top_k = CANDIDATES, vector_store_query_mode="sparse")
hybrid_pool = QueryFusionRetriever([dense_pool,keyword_pool], similarity_top_k = CANDIDATES, num_queries = 1, mode="reciprocal_rerank", use_async=False )

retrievers = {"dense": dense,
        "keyword": keyword,
        "hybrid": hybrid,
        "hybrid_pool10": hybrid_pool,
        }
if RERANK:
    reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base",top_n=TOP_K)

retriever = retrievers[MODE]
records = []

for entry in data:
    if entry["evidence"] == "":
        continue
    question = entry["question"]
    if REWRITE:
        question = query_rewrite.rewrite_query(question)
    evidence = normalize(entry["evidence"])
    rank = None
    results = retriever.retrieve(question)



    if MODE == "hybrid_pool10" and RERANK:
        results = reranker.postprocess_nodes(results, query_str=question)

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
if RERANK and MODE == "hybrid_pool10":
    suffix="rerank"
else:
    suffix=""

if REWRITE:
    suffix_rew="rewrite"
else:
    suffix_rew=""

with open(f"eval/results/{TABLE}_{MODE}_{suffix}_{suffix_rew}.json", "w",encoding="utf-8") as f:
    json.dump(records, f, indent=2)