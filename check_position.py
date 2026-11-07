from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core import VectorStoreIndex
import re
import rag_setup

question = "What are the age and residency requirements to become President?"
evidence = "fourteen Years a Resident"

def normalize(text):
    normalized = re.sub(r"\s+", " ", text)

    return normalized.lower()

rag_setup.configure_models()
index = VectorStoreIndex.from_vector_store(rag_setup.get_hybrid_vector_store())

dense_pool = index.as_retriever(similarity_top_k = 10,vector_store_query_mode="default")
keyword_pool = index.as_retriever(similarity_top_k = 10, vector_store_query_mode="sparse")
hybrid_pool = QueryFusionRetriever([dense_pool,keyword_pool], similarity_top_k = 10, num_queries = 1, mode="reciprocal_rerank", use_async=False )

pool = hybrid_pool.retrieve(question)
norm_evidence = normalize(evidence)

for i, val in enumerate(pool,start = 1):
    chunk_text = normalize(val.text)
    if norm_evidence in chunk_text:
        print(f"Position: {i}")
        print(f"Score: {val.score}")
        print(chunk_text.find(norm_evidence))
        print(len(chunk_text))
