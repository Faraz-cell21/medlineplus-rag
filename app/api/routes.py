"""HTTP routes: health check, search and ask.

The routes are plain `def`, not `async def`: search and the LLM call block
while they work, so FastAPI runs each request in a worker thread instead.
"""

from fastapi import APIRouter, HTTPException

from app.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.config import settings
from app.generation.llm import GenerationError
from app.generation.rag import answer
from app.retrieval.retriever import retrieve
from app.retrieval.vector_store import IndexNotReadyError, get_collection

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        chunks_indexed=get_collection().count(),
        reranker_enabled=settings.rerank_enabled,
        llm_configured=bool(settings.groq_api_key),
    )


@router.post("/search", response_model=SearchResponse, tags=["rag"])
def search(request: SearchRequest) -> SearchResponse:
    """Retrieval only: the chunks that would be sent to the LLM. Useful for debugging."""
    try:
        hits = retrieve(request.question, request.top_k, request.use_reranker)
    except IndexNotReadyError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    return SearchResponse(
        question=request.question,
        # Chroma stores lists as "a; b" strings, so turn groups back into a list.
        hits=[
            SearchHit(**{**hit, "groups": hit["groups"].split("; ") if hit["groups"] else []})
            for hit in hits
        ],
    )


@router.post("/ask", response_model=AskResponse, tags=["rag"])
def ask(request: AskRequest) -> AskResponse:
    """Full RAG: retrieve, generate with Groq, return the answer and its sources."""
    try:
        return AskResponse(**answer(request.question))
    except (IndexNotReadyError, GenerationError) as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
