"""Request and response shapes for the API.

FastAPI uses these to check incoming JSON, shape outgoing JSON and build /docs.
"""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

# Spaces are trimmed first, so "   " counts as empty and is rejected.
Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]


class AskRequest(BaseModel):
    question: Question = Field(examples=["What does a high A1C mean?"])


class Source(BaseModel):
    number: int = Field(description="The [n] used in the answer")
    title: str
    url: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source] = Field(description="Only the sources the answer cites")


class SearchRequest(BaseModel):
    question: Question = Field(examples=["sudden weakness on one side of the face"])
    top_k: int | None = Field(default=None, ge=1, le=20, description="Defaults to TOP_K")
    use_reranker: bool | None = Field(default=None, description="Defaults to RERANK_ENABLED")


class SearchHit(BaseModel):
    chunk_id: str
    topic_id: str
    title: str
    url: str
    chunk_index: int
    text: str
    score: float = Field(description="Vector search cosine similarity, 0 to 1")
    rerank_score: float | None = Field(
        default=None, description="Reranker score, above 0 means likely relevant"
    )
    groups: list[str]
    source: str = Field(description="Credit line, e.g. 'NIH: National Cancer Institute'")


class SearchResponse(BaseModel):
    question: str
    hits: list[SearchHit]


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    chunks_indexed: int
    reranker_enabled: bool
    llm_configured: bool
