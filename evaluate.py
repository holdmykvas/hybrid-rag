import json
import re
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
    print(entry["id"], entry["category"], rank)
