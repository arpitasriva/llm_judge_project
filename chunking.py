"""
Chunking utilities.

Default: 500 tokens per chunk, 50 token overlap (roughly 10%% overlap).
We chunk on tokens (via tiktoken) rather than raw characters so chunk size
is consistent regardless of how "wordy" the source text is.
"""
import hashlib
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """Split text into overlapping chunks measured in tokens.

    Returns a list of dicts: {"text": str, "chunk_index": int}
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = _ENC.encode(text)
    chunks = []
    start = 0
    idx = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_str = _ENC.decode(chunk_tokens)
        chunks.append({"text": chunk_str, "chunk_index": idx})
        idx += 1
        if end == len(tokens):
            break
        start += (chunk_size - overlap)
    return chunks


def chunk_id(source_id: str, chunk_index: int, chunk_text_str: str) -> str:
    """Deterministic ID for a chunk, used for idempotent re-ingest.

    Hashing (source_id, chunk_index, chunk content) means:
      - re-ingesting the same file produces the same IDs -> upsert, no dupes.
      - if the underlying text at that chunk position changes, the ID changes
        too, so we don't silently keep stale content.
    """
    h = hashlib.sha256()
    h.update(source_id.encode("utf-8"))
    h.update(str(chunk_index).encode("utf-8"))
    h.update(chunk_text_str.encode("utf-8"))
    return h.hexdigest()
