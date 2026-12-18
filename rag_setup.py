import os
from dotenv import load_dotenv

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import PromptTemplate


load_dotenv()
EMBED_DIM = 768

QA_PROMPT = PromptTemplate(
"""
We have provided context info below.
----------------------
{context_str}
----------------------
Given only this information,please answer the question: {query_str}
If the answer is not in the context, say "I don't know."
""")

def configure_models():
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-base-en-v1.5")
    Settings.llm = Ollama(model="llama3.1", request_timeout=360.0, context_window=4096, temperature=0)


def get_vector_store():
    return PGVectorStore.from_params(
        database=os.getenv("POSTGRES_DB"),
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        table_name="documents",
        embed_dim=EMBED_DIM,
        hybrid_search=False,
    )

def get_hybrid_vector_store(table_name="documents_hybrid"):
    return PGVectorStore.from_params(
        database=os.getenv("POSTGRES_DB"),
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        table_name=table_name,
        embed_dim=EMBED_DIM,
        hybrid_search=True,
        text_search_config="english"
    )

def build_pool_retriever(table_name, candidates=10):
    index = VectorStoreIndex.from_vector_store(get_hybrid_vector_store(table_name=table_name))
    dense = index.as_retriever(similarity_top_k=candidates, vector_store_query_mode="default")
    keyword = index.as_retriever(similarity_top_k=candidates, vector_store_query_mode="sparse")
    hybrid = QueryFusionRetriever([dense, keyword], similarity_top_k=candidates, num_queries=1, mode="reciprocal_rerank",
                                  use_async=False)
    return hybrid

def build_query_engine(table_name):
    retriever = build_pool_retriever(table_name="documents_hybrid_256")
    reranker = get_reranker()
    return RetrieverQueryEngine.from_args(retriever=retriever, node_postprocessors=[reranker],text_qa_template=QA_PROMPT)

def get_reranker(top_n=3):
    return SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=top_n)



if __name__ == "__main__":
    configure_models()
    print(get_vector_store())