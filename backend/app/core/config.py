"""
Application settings loaded from environment / .env file.

Historical inconsistencies fixed here
------------------------------------
1. `EMBEDDING_MODEL_NAME` was set to `BAAI/bge-large-en-v1.5`, but both README
   and ARCHITECTURE.md describe the system as running on
   `sentence-transformers/all-MiniLM-L6-v2`. BGE also requires a `"query: "` /
   `"passage: "` prefix that no code path applied, so the deployed pipeline was
   both misdescribed and running with a suboptimal query representation. The
   defaults now match the documented model.

2. `SIMILARITY_THRESHOLD`, `TOP_K_RERANK`, `HYBRID_SEARCH_WEIGHT_DENSE`,
   `HYBRID_SEARCH_WEIGHT_SPARSE` and `LOCAL_EMBEDDING_MODEL` were declared but
   never read anywhere in the codebase (verified with a repo-wide grep). Keeping
   dead knobs in a settings object misleads anyone tuning the system into
   thinking they are adjusting behaviour when they are not. Removed.

3. `LOCAL_RERANKER_MODEL` is kept because `retriever.py` and the eval harness do
   consult it as a filesystem cache hint. The weights themselves are no longer
   committed to the repo (see README "Setup"); they are downloaded on first
   use.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Knowledge Assistant API"

    # Providers
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    EMBEDDING_PROVIDER: str = "huggingface"
    LLM_PROVIDER: str = "groq"
    LOG_LEVEL: str = "INFO"

    # Index location
    FAISS_INDEX_PATH: str = "data/faiss_index"

    DEMO_CORPUS_PATH: str = ""
    BUNDLED_INDEX_PATH: str = ""
    INGEST_API_KEY: str = ""
    MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
    CORS_ORIGINS: list[str] = []
    STATIC_DIR: str = ""

    # Chunking
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100

    # Retrieval
    ENABLE_RERANKER: bool = True
    TOP_K_RETRIEVAL: int = 40
    MAX_CONTEXT_CHUNKS: int = 6
    RERANK_CANDIDATES: int = 20

    # Models
    EMBEDDINGS_LOCAL_ONLY: bool = False
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    LOCAL_RERANKER_MODEL: str = "models_fixed/ms-marco-MiniLM-L-6-v2"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
