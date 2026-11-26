"""ChromaDB vector store: index chunks and run semantic search."""

import shutil
import sqlite3
import uuid

import chromadb
import numpy as np

from app.config import settings
from app.retrieval.embedder import embed_query

BATCH_SIZE = 500
FETCH_MULTIPLIER = 4


class IndexNotReadyError(RuntimeError):
    """The ChromaDB collection is empty, so there is nothing to search."""


def get_collection(reset: bool = False) -> chromadb.Collection:
    """Open the persistent collection. With reset=True, delete and recreate it."""
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    if reset:
        existing = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
        if settings.chroma_collection in existing:
            client.delete_collection(settings.chroma_collection)

    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks: list[dict], vectors: np.ndarray) -> int:
    """Store chunk text, metadata and precomputed vectors. Returns the stored count."""
    collection = get_collection(reset=True)

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=vectors[start : start + BATCH_SIZE].tolist(),
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "topic_id": c["topic_id"],
                    "title": c["title"],
                    "url": c["url"],
                    "chunk_index": c["chunk_index"],
                    # Chroma metadata must be simple values, so lists become strings.
                    "groups": "; ".join(c["groups"]),
                    "also_called": "; ".join(c["also_called"]),
                    "source": c["source"],
                }
                for c in batch
            ],
        )

    return collection.count()


def remove_unused_folders() -> list[str]:
    """Delete index folders left behind by earlier rebuilds. Returns their names.

    Deleting a collection removes it from Chroma's database but leaves its
    folder on disk, so every rebuild leaves one more. Chroma lists the folders
    still in use in the 'segments' table; any other folder is unused.
    """
    db_path = settings.chroma_dir / "chroma.sqlite3"
    if not db_path.exists():
        return []
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        in_use = {row[0] for row in db.execute("SELECT id FROM segments")}

    removed = []
    for folder in settings.chroma_dir.iterdir():
        # Only touch folders that look like Chroma index folders.
        if not folder.is_dir() or not (folder / "header.bin").exists():
            continue
        try:
            uuid.UUID(folder.name)
        except ValueError:
            continue
        if folder.name not in in_use:
            shutil.rmtree(folder)
            removed.append(folder.name)
    return removed


def search(
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    max_per_topic: int | None = None,
) -> list[dict]:
    """Return up to top_k similar chunks scoring at least min_score.

    At most max_per_topic chunks come from any one topic. Arguments left as
    None use the values in settings. The result can be empty.
    """
    top_k = settings.top_k if top_k is None else top_k
    min_score = settings.min_score if min_score is None else min_score
    max_per_topic = settings.max_chunks_per_topic if max_per_topic is None else max_per_topic

    collection = get_collection()
    total = collection.count()
    if total == 0:
        raise IndexNotReadyError("Index is empty. Run: python -m scripts.build_index")

    # Fetch extra candidates so the per-topic cap still leaves top_k hits.
    result = collection.query(
        query_embeddings=[embed_query(query).tolist()],
        n_results=min(top_k * FETCH_MULTIPLIER, total),
    )

    hits = []
    for chunk_id, text, meta, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        score = 1 - distance  # cosine distance -> similarity
        if score < min_score:
            break  # results are sorted, so the rest are lower
        hits.append({"chunk_id": chunk_id, "text": text, "score": score, **meta})
    return limit_per_topic(hits, max_per_topic, top_k)


def limit_per_topic(hits: list[dict], max_per_topic: int, top_k: int) -> list[dict]:
    """Keep hits in their current order, at most max_per_topic per topic, up to top_k."""
    kept = []
    per_topic: dict[str, int] = {}
    for hit in hits:
        count = per_topic.get(hit["topic_id"], 0)
        if count >= max_per_topic:
            continue
        per_topic[hit["topic_id"]] = count + 1
        kept.append(hit)
        if len(kept) == top_k:
            break
    return kept