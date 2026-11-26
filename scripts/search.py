"""Search the ChromaDB index from the command line.

Run from the project root:
    python -m scripts.search "what does a high A1C mean"
    python -m scripts.search "how can I lower my cholesterol" --top-k 5
    python -m scripts.search "best running shoes" --min-score 0
    python -m scripts.search "sudden weakness on one side of the face" --no-rerank
"""

import argparse

from app.retrieval.retriever import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search over MedlinePlus chunks.")
    parser.add_argument("query", help="Your question")
    parser.add_argument("--top-k", type=int, default=None, help="Number of results (default from settings)")
    parser.add_argument("--min-score", type=float, default=None, help="Minimum similarity (default from settings)")
    parser.add_argument("--no-rerank", action="store_true", help="Vector search only, skip the reranker")
    args = parser.parse_args()

    print(f"Query: {args.query}\n")
    hits = retrieve(
        args.query, args.top_k, use_reranker=False if args.no_rerank else None, min_score=args.min_score
    )
    if not hits:
        print("No results above the minimum score. Try --min-score 0 to see raw matches.")
    for rank, hit in enumerate(hits, start=1):
        snippet = hit["text"][:200].replace("\n", " ")
        scores = f"vector {hit['score']:.3f}"
        if "rerank_score" in hit:
            scores += f" | rerank {hit['rerank_score']:.1f}"
        print(f"{rank}. [{scores}] {hit['title']} (chunk {hit['chunk_index']})")
        print(f"   Groups: {hit['groups']}")
        print(f"   {hit['url']}")
        print(f"   {snippet}...\n")


if __name__ == "__main__":
    main()