import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from backend.app.rag.pipeline import RAGPipeline, event
from backend.app.rag.generator import GenerationRateLimited
from backend.app.core.constants import DATASET_GUIDANCE, GENERAL_QUESTION_REDIRECT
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

WELCOME = "Hello! Welcome to the AI Knowledge Assistant. " + DATASET_GUIDANCE
GREETING = r"(?:hi+|he+llo+|he+y+)(?: there| bot| assistant)?"
WELCOME_INTENT = re.compile(
    rf"{GREETING}|good (?:morning|afternoon|evening)|"
    r"help|what can (?:i ask|you do|you answer)|what can i ask (?:you|about)"
)
PROJECT_OVERVIEW = (
    "This is the AI Knowledge Assistant, a research chatbot. It searches indexed passages "
    "and uses them to answer questions with links to the supporting excerpts. The public demo "
    "indexes arXiv abstracts, selected full-text ACL Anthology papers, and curated research notes "
    "on AI, machine learning, language, and computer vision."
)
PROJECT_QUESTION = re.compile(
    rf"(?:{GREETING} )?(?:"
    r"(?:what is|what s|whats|tell me about) (?:this|your|the) "
    r"(?:(?:rag|research) )?(?:project|app|chatbot|assistant)(?: about)?"
    r"|(?:what|which) (?:dataset|corpus|sources|papers) "
    r"(?:is used|are used|do you (?:use|index|search)|does this (?:app|project|assistant) use)"
    r"|what(?: is| s) in (?:the|this|your) (?:dataset|corpus|index)"
    r"|how does this (?:rag )?(?:app|project|chatbot|assistant) work"
    r")"
)
COLLECTION_QUESTION = re.compile(
    rf"(?:{GREETING} )?(?:(?:what is|what s|whats|what does|define|explain|tell me about) )?"
    r"(?:the )?(acl anthology|acl|anthology|arxiv)(?: mean| stand for)?(?: please)?"
)
ACL_ANTHOLOGY_REPLY = (
    "ACL stands for Association for Computational Linguistics. The "
    "[ACL Anthology](https://aclanthology.org/) is a library of research on language "
    "and computing. This assistant indexes selected full-text papers from that library."
)
COLLECTION_REPLIES = {
    "acl": ACL_ANTHOLOGY_REPLY,
    "acl anthology": ACL_ANTHOLOGY_REPLY,
    "anthology": (
        "An anthology is a collection of works. Here, I mean the "
        "[ACL Anthology](https://aclanthology.org/), a library of language research. "
        "You can ask me about the papers from it that I've indexed."
    ),
    "arxiv": (
        "[arXiv](https://arxiv.org/) is a public research repository. I index abstracts "
        "from selected arXiv papers, so I can help with questions those abstracts cover."
    ),
}
GENERAL_DEFINITION_INTENT = re.compile(
    rf"(?:{GREETING} )?(?:(?:what is|what s|whats|define|explain|tell me about|what does) )?"
    r"(?:machine learning|ml|artificial intelligence|ai|natural language processing|nlp|"
    r"large language models?|llms?)(?: stand for)?(?: please)?"
)


def quick_reply(question: str) -> QueryResponse | None:
    clauses = [
        " ".join(re.sub(r"[^\w\s]", " ", clause).split())
        for clause in re.split(r"[?!.;\n]+", question.casefold())
    ]
    clauses = [clause for clause in clauses if clause]
    if clauses and any(PROJECT_QUESTION.fullmatch(clause) for clause in clauses) and all(
        PROJECT_QUESTION.fullmatch(clause) or WELCOME_INTENT.fullmatch(clause)
        for clause in clauses
    ):
        return QueryResponse(answer=PROJECT_OVERVIEW, citations=[], abstained=False)
    text = " ".join(clauses)
    if WELCOME_INTENT.fullmatch(text):
        return QueryResponse(answer=WELCOME, citations=[], abstained=False)
    if match := COLLECTION_QUESTION.fullmatch(text):
        return QueryResponse(answer=COLLECTION_REPLIES[match[1]], citations=[], abstained=False)
    if GENERAL_DEFINITION_INTENT.fullmatch(text):
        return QueryResponse(answer=GENERAL_QUESTION_REDIRECT, citations=[], abstained=True)
    return None


def get_rag_pipeline() -> RAGPipeline:
    from backend.app.main import rag_pipeline
    if not rag_pipeline:
        logger.error("Attempted RAG query before engine initialization.")
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    if not rag_pipeline.retriever.store.is_ready:
        raise HTTPException(status_code=503, detail="Search index is empty")
    return rag_pipeline

@router.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    if reply := quick_reply(request.question):
        return reply
    pipeline = get_rag_pipeline()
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
async def stream_documents(request: QueryRequest):
    """Async generator stream using Server-Sent Events (SSE)."""
    if reply := quick_reply(request.question):
        return StreamingResponse(iter([event({
            "final": reply.answer, "citations": [], "abstained": reply.abstained, "is_final": True
        })]), media_type="text/event-stream")
    pipeline = get_rag_pipeline()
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
