"""Embed all chunks and store them in ChromaDB.

Run from the project root:
    python -m scripts.build_index

Re-running rebuilds the collection from scratch.
"""

import json

from app.config import settings
from app.retrieval.embedder import embed_texts
from app.retrieval.vector_store import index_chunks, remove_unused_folders


def main() -> None:
    path = settings.processed_data_dir / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    print(f"Embedding {len(chunks)} chunks with {settings.embedding_model}...")
    vectors = embed_texts([c["embed_text"] for c in chunks], show_progress=True)

    stored = index_chunks(chunks, vectors)
    print(f"Stored {stored} chunks in collection '{settings.chroma_collection}'")
    print(f"Location: {settings.chroma_dir}")

    removed = remove_unused_folders()
    if removed:
        print(f"Removed {len(removed)} unused folder(s) from earlier builds: {', '.join(removed)}")


if __name__ == "__main__":
    main()