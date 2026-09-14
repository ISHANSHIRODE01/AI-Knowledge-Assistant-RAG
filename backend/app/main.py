import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.query import router as query_router
from backend.app.api.ingest import router as ingest_router
from backend.app.api.health import router as health_router
from backend.app.vector_store.faiss_store import FAISSIndexStore
from backend.app.rag.pipeline import RAGPipeline
from backend.app.core.config import settings

app = FastAPI(title=settings.PROJECT_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_store = FAISSIndexStore(embedding_provider=settings.EMBEDDING_PROVIDER)
rag_pipeline = None

@app.on_event("startup")
async def startup_event():
    global rag_pipeline
    
    # Check if index exists
    index_path = settings.FAISS_INDEX_PATH
    if os.path.exists(os.path.join(index_path, "index.faiss")):
        try:
            vector_store.load_index(index_path)
            print(f"Loaded existing FAISS index from {index_path}")
        except Exception as e:
            print(f"Failed to load FAISS index: {e}")
            vector_store.initialize_empty_store()
    else:
        print("Initializing empty FAISS index")
        vector_store.initialize_empty_store()
        
    rag_pipeline = RAGPipeline(vector_store)

@app.get("/")
async def root():
    return {"message": "Welcome to AI Knowledge Assistant API. Access /docs for API documentation.", "version": "1.0.0"}

app.include_router(query_router, prefix="/api/v1")
app.include_router(ingest_router, prefix="/api/v1")
app.include_router(health_router, prefix="/api/v1")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
