from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
import shutil
import os
from backend.app.services.document_loader import DocumentLoaderService
from backend.app.services.chunker import ChunkerService
from backend.app.core.config import settings

router = APIRouter()

class IngestArxivRequest(BaseModel):
    query: str
    max_docs: int = 5

@router.post("/ingest/arxiv")
async def ingest_arxiv(request: IngestArxivRequest):
    try:
        from backend.app.main import vector_store
        
        # Load
        docs = DocumentLoaderService.load_arxiv(request.query, max_docs=request.max_docs)
        
        # Chunk
        chunker = ChunkerService()
        chunks = chunker.chunk_documents(docs)
        
        # Store
        if vector_store.vector_store is None:
            vector_store.create_from_chunks(chunks)
        else:
            vector_store.vector_store.add_documents(chunks)
            
        vector_store.save_index(settings.FAISS_INDEX_PATH)
        
        return {"message": f"Successfully ingested {len(docs)} arxiv papers and created {len(chunks)} chunks."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    """
    Uploads and processes new PDF documents.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
    try:
        from backend.app.main import vector_store
        
        # Save temp file
        temp_file_path = f"data/{file.filename}"
        os.makedirs("data", exist_ok=True)
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Load
        docs = DocumentLoaderService.load_pdf(temp_file_path)
        
        # Add metadata source
        for doc in docs:
            doc.metadata["title"] = file.filename
            doc.metadata["source"] = "User Upload"
            
        # Chunk
        chunker = ChunkerService()
        chunks = chunker.chunk_documents(docs)
        
        # Store
        if vector_store.vector_store is None:
            vector_store.create_from_chunks(chunks)
        else:
            vector_store.vector_store.add_documents(chunks)
            
        vector_store.save_index(settings.FAISS_INDEX_PATH)
        
        # Clean up
        os.remove(temp_file_path)
        
        return {"message": f"Successfully ingested {file.filename} and created {len(chunks)} chunks."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/documents")
async def list_documents():
    from backend.app.main import vector_store
    if vector_store.vector_store is None:
        return {"documents": []}
    
    # Since we are using an InMemoryDocstore
    docstore = vector_store.vector_store.docstore._dict
    docs = []
    seen = set()
    for doc_id, doc in docstore.items():
        title = doc.metadata.get("title", "Unknown")
        source = doc.metadata.get("source", "Unknown")
        key = f"{title}_{source}"
        if key not in seen:
            seen.add(key)
            docs.append({"title": title, "source": source})
            
    return {"documents": docs}
