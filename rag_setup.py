from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import PromptTemplate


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
    Settings.llm = Ollama(model="llama3.1", request_timeout=360.0, context_window=4096)


def get_vector_store():
    return PGVectorStore.from_params(
        database="rag",
        host="localhost",
        port="5433",
        user="rag",
        password="rag",
        table_name="documents",
        embed_dim=EMBED_DIM,
        hybrid_search=False,
    )

def get_hybrid_vector_store():
    return PGVectorStore.from_params(
        database="rag",
        host="localhost",
        port="5433",
        user="rag",
        password="rag",
        table_name="documents_hybrid",
        embed_dim=EMBED_DIM,
        hybrid_search=True,
        text_search_config="english"
    )

if __name__ == "__main__":
    configure_models()
    print(get_vector_store())