import query_rewrite
import rag_setup
from typing import Optional
from fastapi import FastAPI
from llama_index.core.query_engine import RetrieverQueryEngine
from pydantic import BaseModel


rag_setup.configure_models()
retriever = rag_setup.build_pool_retriever(table_name="documents_hybrid_256")
reranker = rag_setup.get_reranker()
query_engine = RetrieverQueryEngine.from_args(retriever=retriever, node_postprocessors=[reranker], text_qa_template=rag_setup.QA_PROMPT)

class Query(BaseModel):
    question: str

class Source(BaseModel):
    file_name: Optional[str] = None
    score: Optional[float] = None
    text: str

class AskResponse(BaseModel):
    answer:str
    sources: list[Source]


app = FastAPI()

@app.post("/ask", response_model=AskResponse)
def ask(request: Query):
    rewritten_question = query_rewrite.rewrite_query((request.question))
    response = query_engine.query(rewritten_question)
    sourcelist = []
    for node in response.source_nodes:
        source = Source(file_name=node.metadata.get("file_name"), text=node.text[:300],score=node.score)
        sourcelist.append(source)
    return AskResponse(answer=str(response),sources=sourcelist)

@app.get("/health")
def health():
    return {"status": "ok"}

