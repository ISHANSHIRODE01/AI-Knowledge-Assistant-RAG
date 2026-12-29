from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.generator import GenerationRateLimited
from backend.app.core.logger import logger

router = APIRouter()

class Message(BaseModel):
    role: str
    content: str = Field(max_length=12000)
    
class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = None
    history: Optional[List[Message]] = Field(default_factory=list, max_length=20)

class Citation(BaseModel):
    id: str
    url: Optional[str] = None
    pdf_url: Optional[str] = None
    title: str
    source: str
    snippet: Optional[str] = None
    evidence_type: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    license: Optional[str] = None
    authors: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    abstained: bool

def get_rag_pipeline() -> RAGPipeline:
    from backend.app.main import rag_pipeline
    if not rag_pipeline:
        logger.error("Attempted RAG query before engine initialization.")
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    if not rag_pipeline.retriever.store.is_ready:
        raise HTTPException(status_code=503, detail="Search index is empty")
    return rag_pipeline

@router.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest, pipeline: RAGPipeline = Depends(get_rag_pipeline)):
    try:
        result = pipeline.answer_question(request.question, request.history)
        return QueryResponse(
            answer=result["answer"],
            citations=[Citation(**c) for c in result["citations"]],
            abstained=result["abstained"]
        )
    except GenerationRateLimited as exc:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
        raise HTTPException(429, str(exc), headers=headers) from exc
    except Exception as e:
        logger.error(f"Failed handling /query request: {e}")
        raise HTTPException(status_code=500, detail="Query failed")

@router.post("/stream")
async def stream_documents(request: QueryRequest, pipeline: RAGPipeline = Depends(get_rag_pipeline)):
    """Async generator stream using Server-Sent Events (SSE)."""
    try:
        logger.info("Opening HTTP Server-Sent Event connection for streaming.")
        return StreamingResponse(
            pipeline.answer_question_stream(request.question, request.history),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive"
            }
        )
    except Exception as e:
        logger.error(f"Failed handling /stream request: {e}")
        raise HTTPException(status_code=500, detail="Query failed")
