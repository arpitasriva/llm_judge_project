# Cost-Efficient RAG Application

A QA service over a document corpus, backed by **ChromaDB** (embedded, self-hosted,
no always-on pod billing), with grounded, cited answers and honest evaluation.

## Why ChromaDB

Chosen over pgvector/Qdrant/LanceDB/FAISS/sqlite-vec because it:
- Runs embedded (no separate server process to manage) but persists to disk.
- Has first-class metadata filtering built in, satisfying the filter requirement without extra plumbing.
- Has a simple upsert API, which makes idempotent re-ingest straightforward (see below).

*(If benchmarking a second store for bonus points, LanceDB is the natural pick — also embedded, columnar, and worth comparing latency/cost against.)*

## Setup

### Prerequisites
- Python 3.10+
- An OpenAI API key (for embeddings + generation) — swap in any provider by editing `store.py` / `generate.py` if you'd rather not use OpenAI.

### Install
```bash
git clone <your-repo-url>
cd rag_app
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENAI_API_KEY
```

### Ingest a corpus
```bash
python ingest.py --folder ./data --chunk-size 500 --overlap 50
```
Re-running this on the same folder does **not** duplicate vectors — chunk IDs are
a deterministic hash of `(source path, chunk index, chunk text)`, so Chroma's
`upsert` overwrites in place. Verify with:
```bash
python -c "from store import collection_count; print(collection_count())"
```
Run ingest twice and confirm the count doesn't change.

### Run the API
```bash
uvicorn app:app --reload --port 8000
```
```bash
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the refund policy?", "top_k": 5}'
```

### Run evaluation
1. Fill in real questions + `relevant_sources` in `eval/questions.json` (15-30 questions, based on your actual ingested corpus).
2. `python eval/run_eval.py --questions eval/questions.json --top-k 5 --out eval/results.json`
3. `python eval/cost_comparison.py` for the cost table (edit the pricing constants first — see the note printed at the bottom of that script).

## Design decisions & trade-offs

**Chunking (500 tokens, 50 overlap):** Small enough to keep retrieval precise
(a chunk mostly discusses one topic), large enough to preserve context within
a chunk. Overlap prevents a fact from being split exactly across a chunk boundary.
*Fill in what you observed at other settings once you've actually tested — e.g.
did 200-token chunks hurt answer completeness? Did 1000-token chunks hurt precision?*

**No-context handling:** `generate.py` checks the minimum retrieval distance
against `NO_CONTEXT_DISTANCE_THRESHOLD` before even calling the generation
model. If nothing is close enough, it returns a fixed "I don't have enough
information" response without spending a generation call — cheaper and
prevents hallucination by construction rather than relying on prompting alone.

**Idempotent re-ingest:** see chunking.py `chunk_id()` — deterministic hashing
means re-running ingestion is safe to do repeatedly (e.g., in a cron job or CI).

**Cost trade-off accepted:** self-hosting means you own uptime/backup/scaling,
which a managed DB would otherwise handle. Worth it when the index is large but
lightly queried (the exact scenario in the assignment brief) — switch back to
managed once query volume or reliability requirements justify the operational cost.

## What's still a placeholder (fill in before submitting)

- `eval/questions.json` — currently has 2 template rows, needs 15-30 real questions against your actual corpus.
- `eval/cost_comparison.py` — pricing constants are placeholders; replace with current, cited pricing.
- The `.docx` submission template's reflection sections (1.5, 2.5) — write these yourself, based on what actually happened when you ran this.
