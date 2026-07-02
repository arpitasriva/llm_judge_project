"""
FastAPI service exposing the RAG pipeline over HTTP.

Run:
    uvicorn app:app --reload --port 8000

Query:
    curl -X POST http://localhost:8000/query \
         -H "Content-Type: application/json" \
         -d '{"question": "What is the refund policy?", "top_k": 5}'
"""
import logging
import time
import os
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from store import query as vector_query
from generate import answer_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag")

app = FastAPI(title="Cost-Efficient RAG Service")

DEFAULT_TOP_K = int(os.getenv("TOP_K", 5))


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    source_filter: str | None = None  # metadata filter example


class QueryResponse(BaseModel):
    answer: str
    cited_chunks: list[str]
    no_context: bool
    retrieved_chunk_count: int
    latency_ms: float
    usage: dict | None = None


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest):
    start = time.time()
    top_k = req.top_k or DEFAULT_TOP_K
    where = {"source": req.source_filter} if req.source_filter else None

    hits = vector_query(req.question, top_k=top_k, where=where)
    result = answer_question(req.question, hits)

    total_latency_ms = (time.time() - start) * 1000
    logger.info(
        "query=%r chunks_retrieved=%d cited=%d latency_ms=%.1f tokens=%s",
        req.question, len(hits), len(result["cited_chunks"]), total_latency_ms,
        result.get("usage"),
    )

    return QueryResponse(
        answer=result["answer"],
        cited_chunks=result["cited_chunks"],
        no_context=result["no_context"],
        retrieved_chunk_count=len(hits),
        latency_ms=total_latency_ms,
        usage=result.get("usage"),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
