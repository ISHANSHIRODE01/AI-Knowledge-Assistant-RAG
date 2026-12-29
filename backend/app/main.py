import json
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from backend.app.core.logger import logger
from scripts.build_vector_db import _chunk_documents
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.query import router as query_router
from backend.app.api.ingest import router as ingest_router
from backend.app.api.health import router as health_router
from backend.app.vector_store.faiss_store import FAISSIndexStore
from backend.app.rag.pipeline import RAGPipeline
from backend.app.core.config import settings

vector_store = None
rag_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vector_store, rag_pipeline

    vector_store = FAISSIndexStore(embedding_provider=settings.EMBEDDING_PROVIDER)
    index_path = Path(settings.FAISS_INDEX_PATH)
    persisted = (index_path / "CURRENT").exists() or (index_path / "index.faiss").exists()
    if persisted or settings.BUNDLED_INDEX_PATH:
        active_path = str(index_path) if persisted else settings.BUNDLED_INDEX_PATH
        vector_store.load_index(active_path)
        dimensions = len(vector_store.embeddings.embed_query("index readiness"))
        if vector_store.vector_store.index.d != dimensions:
            raise RuntimeError("Index dimensions differ from the configured embedding model. Rebuild the index.")
    elif settings.DEMO_CORPUS_PATH:
        records = json.loads(Path(settings.DEMO_CORPUS_PATH).read_text(encoding="utf-8"))
        vector_store.create_from_chunks(_chunk_documents(records))
        vector_store.save_index(str(index_path))
    else:
        logger.info("Starting without an index. Ingest documents or configure DEMO_CORPUS_PATH.")

    rag_pipeline = RAGPipeline(vector_store)
    yield


app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)
if settings.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Ingest-API-Key"],
    )


app.include_router(query_router, prefix="/api/v1")
app.include_router(ingest_router, prefix="/api/v1")
app.include_router(health_router, prefix="/api/v1")

if settings.STATIC_DIR:
    app.mount("/", StaticFiles(directory=settings.STATIC_DIR, html=True), name="frontend")
else:
    @app.get("/")
    async def root():
        return {"message": "Welcome to AI Knowledge Assistant API. Access /docs for API documentation.", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
