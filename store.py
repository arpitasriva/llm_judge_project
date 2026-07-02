"""
Vector store wrapper around ChromaDB (embedded, local, no always-on infra cost).
Handles embedding via OpenAI and upsert-based idempotent writes.
"""
import os
import time
import chromadb
from openai import OpenAI

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = 1536  # dimensionality of text-embedding-3-small
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "docs")

_client = OpenAI()
_chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)


def get_collection():
    return _chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(texts, batch_size: int = 100):
    """Embed a list of strings, batched, with basic retry."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(3):
            try:
                resp = _client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
                all_embeddings.extend([d.embedding for d in resp.data])
                break
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    return all_embeddings


def upsert_chunks(ids, texts, metadatas):
    """Idempotent write: same id -> overwrite, not duplicate."""
    collection = get_collection()
    embeddings = embed_texts(texts)
    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(ids)


def query(query_text: str, top_k: int = 5, where: dict | None = None):
    collection = get_collection()
    q_embedding = embed_texts([query_text])[0]
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=top_k,
        where=where,  # metadata filter, e.g. {"source": "handbook.pdf"}
    )
    hits = []
    for doc, meta, dist, cid in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0], results["ids"][0]
    ):
        hits.append({"id": cid, "text": doc, "metadata": meta, "distance": dist})
    return hits


def collection_count():
    return get_collection().count()
