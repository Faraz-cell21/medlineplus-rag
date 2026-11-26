"""Central configuration for the MedlinePlus RAG project.

All settings can be overridden with environment variables or a .env file.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MedlinePlus RAG"
    app_version: str = "0.1.0"

    # Data locations
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"

    # MedlinePlus Health Topics XML (dated file, resolved by the download script)
    medlineplus_xml_page: str = "https://medlineplus.gov/xml.html"

    # Vector store
    chroma_collection: str = "medlineplus_topics"

    # Chunking (sizes are in words, roughly 1.3 to 1.5 tokens per word)
    chunk_max_words: int = 150
    chunk_overlap_words: int = 30

    # Embeddings (local sentence-transformers model, no API key needed)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Retrieval
    top_k: int = 5
    # Hits below this cosine similarity are dropped. Tuned with
    # scripts/eval_retrieval.py: off-topic queries peak near 0.37, the weakest
    # real questions sit near 0.40. Set a little low on purpose, because the
    # LLM prompt is a second filter for weak matches.
    min_score: float = 0.35
    # Cap per topic so one long topic cannot fill every slot.
    max_chunks_per_topic: int = 2

    # Reranker (local cross-encoder). Vector search finds rerank_candidates
    # chunks, the reranker re-scores them and the best top_k are kept.
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    rerank_candidates: int = 20
    # Reranker scores are raw (not 0 to 1): above 0 likely relevant, below 0
    # likely not. Correct matches scored -4.6 or higher in our tests, clear
    # noise -8 or lower. Set low on purpose so emergency topics are kept.
    rerank_min_score: float = -8.0

    # LLM (Groq). Only needed for the generation step.
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    # Low temperature: we want faithful answers from the sources, not creativity.
    llm_temperature: float = 0.2
    # Includes the model's hidden reasoning tokens, so leave some room.
    llm_max_tokens: int = 1024
    # gpt-oss models think before answering. "low" is faster and enough here.
    llm_reasoning_effort: str = "low"


settings = Settings()