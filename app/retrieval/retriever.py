"""Two-stage retrieval: fast vector search finds candidates, the reranker orders them.

    question -> vector search (rerank_candidates hits, min_score cutoff)
             -> reranker (re-score every candidate, rerank_min_score cutoff)
             -> per-topic cap -> top_k hits
"""

from app.config import settings
from app.retrieval.reranker import rerank
from app.retrieval.vector_store import limit_per_topic, search


def retrieve(
    query: str,
    top_k: int | None = None,
    use_reranker: bool | None = None,
    min_score: float | None = None,
    rerank_min_score: float | None = None,
) -> list[dict]:
    """Return up to top_k relevant chunks. Arguments left as None use settings."""
    top_k = settings.top_k if top_k is None else top_k
    use_reranker = settings.rerank_enabled if use_reranker is None else use_reranker
    if not use_reranker:
        return search(query, top_k, min_score)

    rerank_min_score = (
        settings.rerank_min_score if rerank_min_score is None else rerank_min_score
    )

    # Stage 1: no per-topic cap yet, so the reranker sees every candidate.
    n = settings.rerank_candidates
    candidates = search(query, n, min_score, max_per_topic=n)

    # Stage 2: re-score, drop clear misses, then apply the cap on the new order.
    ranked = [h for h in rerank(query, candidates) if h["rerank_score"] >= rerank_min_score]
    return limit_per_topic(ranked, settings.max_chunks_per_topic, top_k)
