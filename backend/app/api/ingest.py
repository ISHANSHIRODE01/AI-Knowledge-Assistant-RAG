from secrets import compare_digest
from hashlib import file_digest
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from backend.app.core.config import settings
from backend.app.services.chunker import ChunkerService
from backend.app.services.document_loader import DocumentLoaderService
from backend.app.services.citation_service import arxiv_id, paper_links

router = APIRouter()


class IngestArxivRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    max_docs: int = Field(default=5, ge=1, le=10)


def require_ingest_key(x_ingest_api_key: str = Header(default="")):
    key = settings.INGEST_API_KEY
    if not key:
        raise HTTPException(403, "Ingestion is disabled")
    if not compare_digest(x_ingest_api_key.encode(), key.encode()):
        raise HTTPException(401, "Invalid ingestion key")


def index_documents(docs):
    from backend.app.main import rag_pipeline

    for doc in docs:
        if identifier := arxiv_id(doc):
            doc.metadata["source"] = f"arxiv:{identifier}"

    chunks = ChunkerService(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP).chunk_documents(docs)
    if not chunks:
        raise HTTPException(422, "No text found in the supplied documents")

    changed = rag_pipeline.retriever.publish(chunks)
    return {
        "message": f"Successfully indexed {changed} chunks." if changed else "Documents already indexed.",
        "documents": len(docs),
        "chunks": changed,
    }


@router.post("/ingest/arxiv", dependencies=[Depends(require_ingest_key)])
def ingest_arxiv(request: IngestArxivRequest):
    docs = DocumentLoaderService.load_arxiv(request.query, max_docs=request.max_docs)
    return index_documents(docs)


def ingest_pdf(file: UploadFile):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    if file.size is None or file.size > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "PDF exceeds the upload limit")
    if file.file.read(5) != b"%PDF-":
        raise HTTPException(400, "Invalid PDF header")
    file.file.seek(0)
    digest = file_digest(file.file, "sha256").hexdigest()
    file.file.seek(0)

    with NamedTemporaryFile(suffix=".pdf", delete=False) as temp:
        path = Path(temp.name)
    try:
        with path.open("wb") as target:
            copyfileobj(file.file, target)
        docs = DocumentLoaderService.load_pdf(str(path))
    finally:
        path.unlink(missing_ok=True)

    for doc in docs:
        doc.metadata.update(title=filename, source="User Upload", doc_id=f"pdf:{digest}")
    return index_documents(docs)


@router.post("/ingest", dependencies=[Depends(require_ingest_key)])
async def ingest_file(request: Request):
    # Require a bounded request before handing the body to the multipart parser.
    length = request.headers.get("content-length", "")
    if not length.isascii() or not length.isdecimal() or len(length) > 12:
        raise HTTPException(411, "A valid Content-Length is required")
    if int(length) > settings.MAX_UPLOAD_BYTES + 64 * 1024:
        raise HTTPException(413, "Upload exceeds the request size limit")

    async with request.form(max_files=1, max_fields=0) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(422, "Expected a multipart PDF in the file field")
        return await run_in_threadpool(ingest_pdf, file)


@router.get("/documents")
def list_documents():
    from backend.app.main import vector_store

    with vector_store.lock:
        if vector_store.vector_store is None:
            return {"documents": []}

        documents = {}
        for doc in vector_store.vector_store.docstore._dict.values():
            title = doc.metadata.get("title") or "Unknown"
            source = doc.metadata.get("source") or "Unknown"
            documents[(title, source)] = {
                "title": title,
                "source": source,
                "evidence_type": doc.metadata.get("evidence_type"),
                **paper_links(doc),
            }
        return {"documents": [documents[key] for key in sorted(documents)],
                "passages": vector_store.chunk_count()}
