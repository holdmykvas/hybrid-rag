from typing import Optional

from fastapi import FastAPI
from llama_index.core import VectorStoreIndex
from pydantic import BaseModel

import rag_setup

rag_setup.configure_models()
index = VectorStoreIndex.from_vector_store(rag_setup.get_vector_store())
query_engine = index.as_query_engine(similarity_top_k = 3, text_qa_template = rag_setup.QA_PROMPT)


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
    response = query_engine.query(request.question)
    sourcelist = []
    for node in response.source_nodes:
        source = Source(file_name=node.metadata.get("file_name"), text=node.text[:300],score=node.score)
        sourcelist.append(source)
    return AskResponse(answer=str(response),sources=sourcelist)

@app.get("/health")
def health():
    return {"status": "ok"}

