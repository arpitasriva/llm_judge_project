"""
Ingestion CLI.

Usage:
    python ingest.py --folder ./data --chunk-size 500 --overlap 50

Re-running on the same folder does NOT create duplicate vectors: chunk IDs
are a deterministic hash of (source path, chunk index, chunk text), so
Chroma's `upsert` overwrites in place instead of appending.
"""
import argparse
import os
from dotenv import load_dotenv

load_dotenv()

from loaders import discover_files, load_file
from chunking import chunk_text, chunk_id
from store import upsert_chunks, collection_count

DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
DEFAULT_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))


def ingest_folder(folder: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP):
    files = discover_files(folder)
    if not files:
        print(f"No supported files found in {folder}")
        return

    total_chunks = 0
    for path in files:
        source_id = os.path.relpath(path, folder)
        print(f"Ingesting {source_id} ...")
        try:
            text = load_file(path)
        except Exception as e:
            print(f"  FAILED to load {source_id}: {e}")
            continue

        if not text.strip():
            print(f"  skipped (no extractable text)")
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        ids = [chunk_id(source_id, c["chunk_index"], c["text"]) for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {"source": source_id, "chunk_index": c["chunk_index"], "chunk_size": chunk_size, "overlap": overlap}
            for c in chunks
        ]
        upsert_chunks(ids, texts, metadatas)
        total_chunks += len(chunks)
        print(f"  {len(chunks)} chunks upserted")

    print(f"\nDone. {total_chunks} chunks processed across {len(files)} files.")
    print(f"Collection now has {collection_count()} vectors total.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="Folder of PDF/HTML/MD files to ingest")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()
    ingest_folder(args.folder, args.chunk_size, args.overlap)
