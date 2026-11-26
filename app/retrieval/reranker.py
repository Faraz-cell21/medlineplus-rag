"""Cross-encoder reranker: re-score candidates by reading the question and chunk together."""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import settings


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load the reranker model once and reuse it."""
    return CrossEncoder(settings.rerank_model)


def rerank(query: str, hits: list[dict]) -> list[dict]:
    """Return hits sorted best first, each with an added 'rerank_score'."""
    if not hits:
        return []

    # Title prefix, like embed_text, so the model knows which topic a chunk is from.
    pairs = [(query, f"{hit['title']}\n\n{hit['text']}") for hit in hits]
    scores = get_reranker().predict(pairs)

    scored = [{**hit, "rerank_score": float(score)} for hit, score in zip(hits, scores)]
    return sorted(scored, key=lambda h: h["rerank_score"], reverse=True)
