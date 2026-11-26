"""FastAPI entry point for the MedlinePlus RAG backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import settings
from app.retrieval.embedder import get_model
from app.retrieval.reranker import get_reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models at startup, so the first question does not wait for them.
    get_model()
    if settings.rerank_enabled:
        get_reranker()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Retrieval-Augmented Generation over MedlinePlus health topics.",
    lifespan=lifespan,
)

app.include_router(router)
