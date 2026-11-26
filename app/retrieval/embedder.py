"""Local embedding model wrapper (sentence-transformers)."""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(settings.embedding_model)


def embed_texts(
    texts: list[str], batch_size: int = 64, show_progress: bool = False
) -> np.ndarray:
    """Embed texts into unit-length vectors, so dot product equals cosine similarity."""
    return get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def count_tokens(texts: list[str]) -> list[int]:
    """Token count per text using the model's own tokenizer (special tokens included)."""
    tokenizer = get_model().tokenizer
    encoded = tokenizer(texts, truncation=False, add_special_tokens=True)
    return [len(ids) for ids in encoded["input_ids"]]