import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from backend.app.rag.pipeline import RAGPipeline, event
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

WELCOME = (
    "Hello! Welcome to the AI Knowledge Assistant. Ask me about the indexed AI research papers: "
    "I can explain a concept, compare methods, or look up an evaluation result from the available sources. "
    "Try one of the example questions below to get started."
)
GREETING = r"(?:hi+|he+llo+|he+y+)(?: there| bot| assistant)?"
WELCOME_INTENT = re.compile(
    rf"{GREETING}|good (?:morning|afternoon|evening)|"
    r"help|what can (?:i ask|you do|you answer)|what can i ask (?:you|about)"
)
DEFINITION_INTENT = re.compile(
    rf"(?:{GREETING} )?(?:(?:what is|what s|whats|define|explain|tell me about|what does) )?"
    r"(?P<term>machine learning|ml|artificial intelligence|ai|natural language processing|nlp|"
    r"large language models?|llms?)(?: stand for)?(?: please)?"
)
PRIMERS = {
    ("machine learning", "ml"): (
        "**Machine learning (ML)** is a branch of AI where a system learns patterns from data "
        "and uses them to make predictions or decisions on new inputs. During training, the model "
        "adjusts based on examples. After training, you can test it on examples it has never seen."
        "\n\n**Example:** A spam filter learns from emails labeled spam or legitimate, then predicts "
        "whether a new email belongs in the spam folder."
    ),
    ("artificial intelligence", "ai"): (
        "**Artificial intelligence (AI)** is the broad field of building systems that perform "
        "tasks such as interpreting language, recognizing images, or planning actions. Machine "
        "learning is one way to build these systems."
        "\n\n**Example:** A navigation system can use a search algorithm to plan a route and a "
        "learned model to estimate traffic delays."
    ),
    ("natural language processing", "nlp"): (
        "**Natural language processing (NLP)** is the field of building systems that analyze or "
        "generate human language."
        "\n\n**Example:** A translation system takes a sentence in one language and produces "
        "a sentence with a similar meaning in another."
    ),
    ("large language model", "large language models", "llm", "llms"): (
        "**A large language model (LLM)** is a neural network trained on large amounts of text. "
        "Generative LLMs learn to predict the next token and can repeat that process to produce "
        "responses."
        "\n\n**Example:** A chatbot can use an LLM to turn a question into an explanation."
    ),
}
PRIMER_BY_TERM = {term: answer for terms, answer in PRIMERS.items() for term in terms}


def quick_reply(question: str) -> QueryResponse | None:
    text = " ".join(re.sub(r"[^\w\s]", " ", question.casefold()).split())
    if WELCOME_INTENT.fullmatch(text):
        return QueryResponse(answer=WELCOME, citations=[], abstained=False)
    if match := DEFINITION_INTENT.fullmatch(text):
        answer = PRIMER_BY_TERM[match["term"]]
        return QueryResponse(
            answer=f"**Background primer**\n\n{answer}\n\nFor a cited research answer, try asking about a specific paper or method.",
            citations=[], abstained=False,
        )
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
            "final": reply.answer, "citations": [], "abstained": False, "is_final": True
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
