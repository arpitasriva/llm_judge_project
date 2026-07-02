"""
Grounded answer generation.

Takes retrieved chunks + a question, asks the LLM to answer ONLY from those
chunks and to cite which chunk IDs it used. If nothing relevant was
retrieved (or the LLM decides the chunks don't answer the question), it
must say so explicitly instead of guessing.
"""
import os
import time
from openai import OpenAI

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gpt-4o-mini")
_client = OpenAI()

# Distance threshold above which we treat retrieval as "nothing relevant".
# Cosine distance: 0 = identical, 2 = opposite. Tune this per embedding model
# once you've looked at real score distributions on your corpus.
NO_CONTEXT_DISTANCE_THRESHOLD = 0.45

SYSTEM_PROMPT = """You are a QA assistant that answers ONLY using the provided context chunks.
Rules:
1. Only use information present in the context chunks below. Do not use outside knowledge.
2. Every claim in your answer must be traceable to a specific chunk. Cite chunks inline as [chunk_id].
3. If the context does not contain enough information to answer, respond exactly with:
   "I don't have enough information in the provided documents to answer this."
   Do not guess or fill gaps with general knowledge.
"""


def build_context_block(hits):
    lines = []
    for h in hits:
        lines.append(f"[{h['id']}] (source: {h['metadata'].get('source')}) {h['text']}")
    return "\n\n".join(lines)


def answer_question(question: str, hits: list, model: str = GENERATION_MODEL):
    if not hits or min(h["distance"] for h in hits) > NO_CONTEXT_DISTANCE_THRESHOLD:
        return {
            "answer": "I don't have enough information in the provided documents to answer this.",
            "cited_chunks": [],
            "no_context": True,
            "usage": None,
        }

    context_block = build_context_block(hits)
    user_prompt = f"Context chunks:\n\n{context_block}\n\nQuestion: {question}\n\nAnswer, citing chunk IDs used:"

    start = time.time()
    resp = _client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    latency_ms = (time.time() - start) * 1000
    answer_text = resp.choices[0].message.content

    cited = [h["id"] for h in hits if h["id"] in answer_text]

    return {
        "answer": answer_text,
        "cited_chunks": cited,
        "no_context": False,
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        },
        "latency_ms": latency_ms,
    }
