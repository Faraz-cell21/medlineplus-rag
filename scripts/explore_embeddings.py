"""Check token limits and try semantic search with plain numpy (no vector DB yet).

Run from the project root:
    python -m scripts.explore_embeddings
    python -m scripts.explore_embeddings "your own question" "another question"

Embeddings are cached in data/processed/embeddings.npy.
Delete that file if you re-run the chunker.
"""

import json
import sys

import numpy as np

from app.config import settings
from app.retrieval.embedder import count_tokens, embed_query, embed_texts, get_model

DEFAULT_QUERIES = [
    "What does a high A1C mean?",
    "how can I lower my cholesterol",
    "warning signs of a heart attack",
    "my tummy hurts after eating",
]


def load_chunks() -> list[dict]:
    path = settings.processed_data_dir / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def report_token_limits(chunks: list[dict]) -> None:
    model = get_model()
    tokens = sorted(count_tokens([c["embed_text"] for c in chunks]))
    limit = model.max_seq_length
    over = sum(1 for t in tokens if t > limit)

    print(f"Model: {settings.embedding_model}")
    print(f"Model max tokens: {limit}")
    print(f"Chunk tokens -> median: {tokens[len(tokens) // 2]}, max: {tokens[-1]}")
    print(f"Chunks over the limit: {over} of {len(tokens)}\n")


def load_or_build_embeddings(chunks: list[dict]) -> np.ndarray:
    cache_path = settings.processed_data_dir / "embeddings.npy"

    if cache_path.exists():
        vectors = np.load(cache_path)
        if len(vectors) == len(chunks):
            print(f"Loaded cached embeddings: {vectors.shape}\n")
            return vectors

    print("Embedding all chunks (this takes a minute on CPU)...")
    vectors = embed_texts([c["embed_text"] for c in chunks], show_progress=True)
    np.save(cache_path, vectors)
    print(f"Embeddings shape: {vectors.shape}\n")
    return vectors


def search(query: str, chunks: list[dict], vectors: np.ndarray, top_k: int = 3) -> None:
    scores = vectors @ embed_query(query)  # cosine similarity, vectors are normalized
    best = np.argsort(scores)[::-1][:top_k]

    print(f"Query: {query}")
    for rank, index in enumerate(best, start=1):
        chunk = chunks[index]
        snippet = chunk["text"][:150].replace("\n", " ")
        print(f"  {rank}. [{scores[index]:.3f}] {chunk['title']} (chunk {chunk['chunk_index']})")
        print(f"     {snippet}...")
    print()


def main() -> None:
    chunks = load_chunks()
    report_token_limits(chunks)
    vectors = load_or_build_embeddings(chunks)

    queries = sys.argv[1:] or DEFAULT_QUERIES
    for query in queries:
        search(query, chunks, vectors)


if __name__ == "__main__":
    main()